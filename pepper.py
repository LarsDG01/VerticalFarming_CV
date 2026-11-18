"""
Randomized bell peppers for Blender (bpy).

Approach
--------
1. Parameters   PepperParams describes one pepper (size, lobes, shape, stem,
                colour). A preset gives (min, max) ranges, or weights for
                choices like lobe count and colour, and PepperGenerator.sample()
                draws a random pepper.
2. Body         A superellipsoid (round <-> boxy) in spherical coordinates,
                tapered towards the bottom. Around it a lobe function
                |cos(n*theta/2)|^k makes the creases between the n lobes. Each
                lobe gets its own size and width.
3. Ends         The top dips into a cavity for the stem. At the bottom the
                lobes reach down as "feet" around a small dimple.
4. Irregularity Oval cross-section, a sideways lean, lobes spiralling slightly,
                unevenly spaced lobes, each with its own crease depth, foot
                length and top/bottom bulge, one shoulder higher than the
                other, large soft dents and small noise bumps.
5. Stem         A ridged, curved tube, thick at the fruit and thinning towards
                the plant, that flares into a star-shaped calyx lying on the
                shoulders. It is a separate child object, so it
                gets its own mask and label.
6. Material     A glossy skin coloured by ripeness: young green -> deep green
                (full size) -> turning (brownish for red) -> mature colour ->
                overripe. The side facing ripen_dir (towards the light) ripens
                first and noise makes the turning front patchy. Darker
                creases, a blossom scar, optional blemishes and micro-bumps.
                Cycles/EEVEE only (Workbench shows flat colour).

The fruit's origin is at its centre, stem pointing +Z (the way peppers hang on
the plant). obj["stem_tip"] holds the end of the stem in local coordinates,
for attaching the pepper to a branch. obj["pepper"] holds the sampled
parameters, for labels or to rebuild the same pepper.

Run from Blender's Text Editor (Alt+P) or:  blender --python random_pepper.py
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
class PepperParams:
    # Body (metres)
    height: float = 0.09
    width: float = 0.085
    lobes: int = 4
    lobe_depth: float = 0.12        # crease depth, fraction of radius
    lobe_sharpness: float = 0.5     # <1: broad lobes and narrow creases
    lobe_variation: float = 0.12    # per-lobe size and width randomness
    lobe_twist: float = 0.0         # lobes spiral top -> bottom, radians
    squareness: float = 3.0         # 2 = round, 3-4 = blocky
    taper: float = 0.15             # bottom radius = (1 - taper) * top radius
    top_dip: float = 0.12           # stem cavity depth, fraction of height
    top_dip_width: float = 0.35     # cavity width, fraction of radius
    bottom_dimple: float = 0.06     # blossom-end dimple, fraction of height
    foot_depth: float = 0.08        # lobes reaching down, fraction of height
    ovality: float = 0.04           # elliptical cross-section
    lean: float = 0.04              # bottom shifted sideways, fraction of width
    bumpiness: float = 0.012        # surface noise, fraction of radius
    lobe_spacing: float = 0.3       # 0 evenly spaced lobes -> 1 clearly uneven
    lobe_irregularity: float = 0.3  # per-lobe crease depth, foot length and top/bottom bulge
    wobble: float = 0.04            # large, soft dents and swellings, fraction of radius
    shoulder_tilt: float = 0.04     # one shoulder higher than the other, fraction of height

    # Stem and calyx
    stem_length: float = 0.03
    stem_radius: float = 0.01       # at the fruit, just above the calyx
    stem_taper: float = 0.5         # tip radius = stem_radius * (1 - stem_taper)
    stem_tilt: float = 0.15         # radians from vertical at the base
    stem_bend: float = 0.6          # extra bend towards the tip, radians
    calyx_radius: float = 0.03
    sepals: int = 6
    sepal_depth: float = 0.3

    # Appearance
    color: str = "red"              # mature colour: red / green / ivory
    hue: float = 0.0                # mature colour, display HSV
    saturation: float = 0.95
    value: float = 0.6
    ripeness: float = 1.0           # 0.2 young green .. 0.5 full green .. 0.75 turning
                                    # (brownish for red) .. 1.0 ripe .. 1.2 overripe
    ripen_dir: tuple = (1.0, 0.0, 0.0)  # side that ripens first (most light), object space
    ripen_side: float = 0.05        # how far that side is ahead, in ripeness
    green_patches: float = 0.0      # unevenness of the ripening, 0 mild -> 1 large unripe areas
    crease_darkening: float = 0.25
    blemish: float = 0.0            # 0 none -> 1 many brown spots
    roughness: float = 0.3
    coat: float = 0.3               # clear-coat gloss (waxy cuticle)
    coat_roughness: float = 0.15
    bump_strength: float = 0.015

    # Resolution
    segments: int = 96
    rings: int = 56

    seed: int = 0

# Presets: (min, max) is sampled uniformly, {option: weight} is a weighted
# choice, and a plain value is used as-is. green_patches and blemish ranges
# start below 0 on purpose: anything <= 0 means "none", so a share of the
# peppers come out clean.
PEPPER_TYPES = {
    "bell": dict(
        height=(0.08, 0.11), width=(0.075, 0.10), lobes={3: 1, 4: 3},
        lobe_depth=(0.08, 0.18), lobe_sharpness=(0.35, 0.6), lobe_variation=(0.08, 0.22),
        lobe_twist=(-0.3, 0.3), squareness=(2.6, 3.6), taper=(0.05, 0.25),
        top_dip=(0.08, 0.15), top_dip_width=(0.3, 0.42), bottom_dimple=(0.04, 0.1),
        foot_depth=(0.04, 0.12), ovality=(0.0, 0.12), lean=(0.0, 0.12),
        bumpiness=(0.005, 0.02),
        lobe_spacing=(0.1, 0.6), lobe_irregularity=(0.15, 0.5), wobble=(0.02, 0.07), shoulder_tilt=(0.0, 0.08),
        stem_length=(0.02, 0.04), stem_radius=(0.008, 0.012), stem_taper=(0.4, 0.55), stem_tilt=(0.0, 0.3),
        stem_bend=(0.2, 1.2), calyx_radius=(0.010, 0.016), sepals=(5, 7),
        color="red", ripeness=(0.2, 1.2),
        green_patches=(-0.4, 0.2), blemish=(-0.1, 0.15), roughness=(0.25, 0.4),
        coat=(0.15, 0.4), coat_roughness=(0.1, 0.25),
    ),
}

    


# HSV ranges (display space) of the mature colour per cultivar
COLOR_HSV = {
    "green":     dict(hue=(0.23, 0.28), saturation=(0.8, 0.92), value=(0.22, 0.32)),
    "red":       dict(hue=(-0.01, 0.012), saturation=(0.9, 1.0), value=(0.5, 0.68)),
    "ivory":     dict(hue=(-0.01, 0.012), saturation=(0.9, 1.0), value=(0.5, 0.68)),   # ivory -> red
}

# Ripening colour stops (ripeness, display HSV). A pepper reaches full size
# while still green, then turns: chlorophyll breaks down while the mature
# pigment builds up, so a red pepper passes through brown on its way to red.
# Before them come the young and full-grown immature colours, after them the
# fruit's own mature colour (1.0) and a darker overripe one (1.2).
IMMATURE_HSV = {
    "default": ((0.26, 0.5, 0.45), (0.29, 0.8, 0.22)),      # light green -> deep green
    "ivory":   ((0.17, 0.08, 0.9), (0.18, 0.13, 0.85)),     # ivory-white instead of green
}
TURNING_HSV = {
    "red":       [(0.62, (0.22, 0.7, 0.2)), (0.74, (0.07, 0.72, 0.21)), (0.87, (0.015, 0.88, 0.4))],
    "green":     [(0.75, (0.25, 0.85, 0.22))],
    "ivory":     [(0.62, (0.12, 0.3, 0.8)), (0.74, (0.06, 0.55, 0.75)), (0.87, (0.015, 0.85, 0.6))],
}
RIPENESS_RANGE = (0.2, 1.2)




# --------------------------------------------------------------------------
# Generator
# --------------------------------------------------------------------------

class PepperGenerator:
    """Samples random PepperParams and builds pepper objects."""

    def __init__(self, preset="bell", seed=None, overrides=None):
        if isinstance(preset, str):
            preset = PEPPER_TYPES[preset]
        self.ranges = {**preset, **(overrides or {})}
        self.seed = seed if seed is not None else random.randrange(2 ** 31)
        self.rng = random.Random(self.seed)

    def _draw(self, f, v):
        if isinstance(v, dict):
            options, weights = zip(*v.items())
            return self.rng.choices(options, weights=weights)[0]
        if isinstance(v, tuple) and f.type is not tuple:
            lo, hi = v
            return self.rng.randint(int(lo), int(hi)) if f.type is int else self.rng.uniform(lo, hi)
        return v

    def sample(self, **overrides):
        """Draw one random PepperParams. Keyword overrides beat the preset."""
        ranges = {**self.ranges, **overrides}
        by_name = {f.name: f for f in fields(PepperParams)}
        kw = {}
        for name, f in by_name.items():
            if name in ranges and name not in ("seed", "hue", "saturation", "value"):
                kw[name] = self._draw(f, ranges[name])
        # colour: explicit hue/saturation/value win, otherwise from the colour's range
        color = kw.get("color", PepperParams.color)
        for name in ("hue", "saturation", "value"):
            src = ranges[name] if name in ranges else COLOR_HSV[color][name]
            kw[name] = self._draw(by_name[name], src)
        if "ripen_dir" not in ranges:       # lit side unknown: a random side
            a = self.rng.uniform(0, 2 * math.pi)
            kw["ripen_dir"] = (math.cos(a), math.sin(a), 0.0)
        kw["seed"] = self.rng.randrange(2 ** 31)
        return PepperParams(**kw)

    def create_random(self, name="Pepper", collection=None, **overrides):
        return self.create(self.sample(**overrides), name, collection)

    def create(self, p: PepperParams, name="Pepper", collection=None, geometry=None):
        """Build the fruit object with its stem as a child. Returns the fruit.
        geometry: pepper_geometry(p), if made already."""
        collection = collection or bpy.context.scene.collection
        body, stem = geometry or pepper_geometry(p)

        fruit_mesh = build_body_mesh(p, f"{name}", body)
        fruit_mesh.materials.append(build_skin_material(p, f"{name}_skin"))
        fruit = bpy.data.objects.new(name, fruit_mesh)
        collection.objects.link(fruit)

        stem_mesh, tip = build_stem_mesh(p, f"{name}_stem", geometry=stem)
        stem_mesh.materials.append(build_stem_material(p, f"{name}_stem"))
        stem = bpy.data.objects.new(f"{name}_stem", stem_mesh)
        collection.objects.link(stem)
        stem.parent = fruit

        fruit["pepper"] = asdict(p)
        fruit["stem_tip"] = tuple(tip)
        return fruit


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------

def _signed_pow(x, e):
    return math.copysign(abs(x) ** e, x)


class _Body:
    """Shape function shared by the body mesh and the calyx placement."""

    def __init__(self, p: PepperParams):
        self.p = p
        rng = random.Random(p.seed)
        self.R = p.width / 2.0
        self.H = p.height
        self.n = max(2, p.lobes)
        v = p.lobe_variation
        self.lobe_scale = [1.0 + rng.uniform(-v, v) for _ in range(self.n)]
        # angle warp -> unevenly spaced lobes; capped so the angle stays monotonic
        amp = min(v * 0.25 + 0.3 * p.lobe_spacing, 0.3)
        self.warp = [(rng.uniform(-1, 1) * amp, rng.uniform(0, 2 * math.pi)) for _ in range(2)]
        self.rot = rng.uniform(0, 2 * math.pi)                   # lobe orientation
        self.lean_dir = rng.uniform(0, 2 * math.pi)
        self.offset = Vector([rng.uniform(-500, 500) for _ in range(3)])
        # per-lobe irregularity
        irr = p.lobe_irregularity
        self.crease_depth = [1.0 + rng.uniform(-irr, irr) for _ in range(self.n)]    # crease after lobe k
        self.lobe_foot = [max(1.0 + 1.5 * rng.uniform(-irr, irr), 0.0) for _ in range(self.n)]
        self.lobe_bulge = [0.3 * rng.uniform(-irr, irr) for _ in range(self.n)]     # + fat at top, - at bottom
        self.shoulder_dir = rng.uniform(0, 2 * math.pi)
        self.offset_wobble = Vector([rng.uniform(-500, 500) for _ in range(3)])

    def lobe(self, theta, z_norm):
        """(lobe factor 0..1 with 1 on a lobe, radial scale, foot factor) at an angle."""
        p, n = self.p, self.n
        th = theta + self.rot + p.lobe_twist * (1.0 - z_norm) * 0.5
        for k, (amp, ph) in enumerate(self.warp, start=1):
            th += amp * math.sin(k * th + ph)
        f = abs(math.cos(n * th / 2.0)) ** p.lobe_sharpness
        u = (th * n / (2 * math.pi)) % n                        # lobe centres at integers
        k0 = int(math.floor(u))
        w = (1.0 - math.cos(math.pi * (u - k0))) * 0.5

        def per_lobe(values):                                    # blend between neighbouring lobes
            return values[k0 % n] * (1 - w) + values[(k0 + 1) % n] * w

        scale = per_lobe(self.lobe_scale) * (1.0 + per_lobe(self.lobe_bulge) * z_norm)
        depth = p.lobe_depth * self.crease_depth[k0 % n]        # f = 1 at lobe centres, so no seam
        return f, scale * (1.0 - depth * (1.0 - f)), per_lobe(self.lobe_foot)

    def point(self, theta, phi):
        """Surface point for angle around (theta) and from the top (phi 0..pi)."""
        p, R, H = self.p, self.R, self.H
        e = 2.0 / max(p.squareness, 1.01)
        s, c = math.sin(phi), math.cos(phi)
        z_norm = _signed_pow(c, e)                       # 1 top .. -1 bottom
        rad = R * abs(s) ** e * (1.0 - p.taper * (1.0 - z_norm) * 0.5)

        f, rfac, foot = self.lobe(theta, z_norm)
        r = rad * rfac
        d = r / R
        z = 0.5 * H * z_norm

        # the stem cavity and blossom end stay clean, so the calyx still fits
        if z_norm > 0:
            ends = math.exp(-(d / (1.3 * p.top_dip_width)) ** 2)
        else:
            ends = math.exp(-(d / 0.3) ** 2)
        free = 1.0 - ends

        if z_norm > 0:   # stem cavity, and one shoulder higher than the other
            z -= p.top_dip * H * math.exp(-(d / p.top_dip_width) ** 2) * z_norm ** 0.5
            z += p.shoulder_tilt * H * d * math.cos(theta - self.shoulder_dir) * z_norm * free
        else:            # blossom end: dimple and lobes reaching down, each its own length
            wb = (-z_norm) ** 2
            z += p.bottom_dimple * H * math.exp(-(d / 0.35) ** 2) * wb
            z -= p.foot_depth * foot * H * (f - 0.5) * 2.0 * wb

        x = r * math.cos(theta) * (1.0 + p.ovality)
        y = r * math.sin(theta) * (1.0 - p.ovality)

        lean = p.lean * p.width * ((1.0 - z_norm) * 0.5) ** 2
        x += lean * math.cos(self.lean_dir)
        y += lean * math.sin(self.lean_dir)

        pos = Vector((x, y, z))
        radial = Vector((x, y, z * 0.5))
        if radial.length > 1e-9:
            bump = p.bumpiness * noise.noise(pos * (4.0 / R) + self.offset)          # small bumps
            dent = p.wobble * free * noise.noise(pos * (1.2 / R) + self.offset_wobble)  # large dents
            pos += radial.normalized() * (bump + dent) * R
        return pos, 1.0 - f, z_norm, d

    def bottom_point(self):
        """Blossom-end pole, shifted with the lean like the rings around it."""
        p = self.p
        lean = p.lean * p.width
        return Vector((lean * math.cos(self.lean_dir), lean * math.sin(self.lean_dir),
                       -0.5 * p.height + p.bottom_dimple * p.height))

    def top_z(self):
        return 0.5 * self.H - self.p.top_dip * self.H

    def surface_z_near_top(self, rho):
        """Approximate height of the top surface at distance rho from the axis."""
        p, R, H = self.p, self.R, self.H
        e = p.squareness / 2.0
        q = min(rho / R, 0.999)
        s = q ** e
        c = math.sqrt(max(0.0, 1.0 - s * s))
        z_norm = c ** (2.0 / p.squareness)
        return 0.5 * H * z_norm - p.top_dip * H * math.exp(-(q / p.top_dip_width) ** 2)


def pepper_geometry(p: PepperParams):
    """(body_geometry(p), stem_geometry(p)): the pepper as plain lists (no Blender
    data yet), so a pose can be tested for collisions before it is built."""
    return body_geometry(p), stem_geometry(p)


def body_geometry(p: PepperParams):
    """Body vertices, faces and attributes {name: values}."""
    body = _Body(p)
    M, N = max(p.segments, 8 * p.lobes), max(p.rings, 12)

    verts, crease, height, blossom = [], [], [], []

    def add(pos, cr, zn, d):
        verts.append(tuple(pos))
        crease.append(cr)
        height.append((zn + 1.0) * 0.5)
        blossom.append(math.exp(-(d / 0.07) ** 2) if zn < 0 else 0.0)
        return len(verts) - 1

    top = add(Vector((0.0, 0.0, body.top_z())), 0.0, 1.0, 0.0)
    rings = []
    for j in range(1, N):
        phi = math.pi * j / N
        ring = []
        for k in range(M):
            ring.append(add(*body.point(2 * math.pi * k / M, phi)))
        rings.append(ring)
    bottom = add(body.bottom_point(), 0.0, -1.0, 0.0)

    faces = []
    for k in range(M):
        k1 = (k + 1) % M
        faces.append((top, rings[0][k], rings[0][k1]))
        faces.append((rings[-1][k], bottom, rings[-1][k1]))
        for r0, r1 in zip(rings, rings[1:]):
            faces.append((r0[k], r1[k], r1[k1], r0[k1]))
    return verts, faces, {"crease": crease, "height": height, "blossom": blossom}


def build_body_mesh(p: PepperParams, name="Pepper", geometry=None):
    verts, faces, attrs = geometry or body_geometry(p)
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    for attr_name, values in attrs.items():
        a = me.attributes.new(attr_name, 'FLOAT', 'POINT')
        a.data.foreach_set("value", values)
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    return me


def stem_geometry(p: PepperParams, rings=24, sides=14):
    """Curved, ridged stem that flares into a star-shaped calyx:
    vertices, faces and the stem tip (local coordinates)."""
    body = _Body(p)
    rng = random.Random(p.seed + 1)
    az = rng.uniform(0, 2 * math.pi)                 # direction the stem bends
    phase = rng.uniform(0, 2 * math.pi)
    bend_dir = Vector((math.cos(az), math.sin(az), 0.0))
    binormal = Vector((-math.sin(az), math.cos(az), 0.0))

    # centre line
    start = Vector((0.0, 0.0, body.top_z() - 0.15 * p.stem_radius))
    us = [(i / rings) ** 1.7 for i in range(rings + 1)]          # denser at the base
    path, dirs = [start], []
    for i, u in enumerate(us):
        a = p.stem_tilt + p.stem_bend * u ** 1.5
        d = Vector((0, 0, 1)) * math.cos(a) + bend_dir * math.sin(a)
        dirs.append(d)
        if i:
            path.append(path[-1] + d * (u - us[i - 1]) * p.stem_length)

    verts, ring_ids = [], []
    for u, c, d in zip(us, path, dirs):
        normal = binormal.cross(d)
        flare = math.exp(-u / 0.1)
        ids = []
        for k in range(sides):
            th = 2 * math.pi * k / sides
            # thick at the fruit, thinning fastest near it, then slowly towards the plant
            r = p.stem_radius * (1.0 - p.stem_taper * u ** 0.6) * (1.0 + 0.06 * math.cos(5 * th))   # ridges
            r += (p.calyx_radius - p.stem_radius) * flare * \
                 (1.0 + p.sepal_depth * math.cos(p.sepals * th + phase))
            v = c + (normal * math.cos(th) + binormal * math.sin(th)) * r
            rho = math.hypot(v.x, v.y)
            if flare > 0.05 and rho > p.stem_radius:   # calyx rests on the shoulders
                v.z = max(v.z, body.surface_z_near_top(rho) + 0.0006)
            verts.append(tuple(v))
            ids.append(len(verts) - 1)
        ring_ids.append(ids)
    tip = path[-1]
    verts.append(tuple(tip))
    cap = len(verts) - 1

    faces = []
    for r0, r1 in zip(ring_ids, ring_ids[1:]):
        for k in range(sides):
            k1 = (k + 1) % sides
            faces.append((r0[k], r0[k1], r1[k1], r1[k]))
    for k in range(sides):
        faces.append((cap, ring_ids[-1][k], ring_ids[-1][(k + 1) % sides]))
    return verts, faces, tip


def build_stem_mesh(p: PepperParams, name="Pepper_stem", rings=24, sides=14, geometry=None):
    """Stem mesh from stem_geometry (or the geometry already made for it), and its tip."""
    verts, faces, tip = geometry or stem_geometry(p, rings, sides)
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    return me, tip


# --------------------------------------------------------------------------
# Materials
# --------------------------------------------------------------------------

def _rgb(h, s, v):
    r, g, b = colorsys.hsv_to_rgb(h % 1.0, min(max(s, 0.0), 1.0), min(max(v, 0.0), 1.0))
    return (r ** 2.2, g ** 2.2, b ** 2.2, 1.0)   # display -> linear


def _socket(sockets, name, kind):
    return next(s for s in sockets if s.name == name and s.type == kind)


class _Nodes:
    """Tiny helper for building shader node trees from code."""

    def __init__(self, mat):
        if mat.node_tree is None:             # Blender < 5
            mat.use_nodes = True
        self.nt = mat.node_tree
        self.nt.nodes.clear()
        self.x = 0

    def new(self, kind, **props):
        n = self.nt.nodes.new(kind)
        self.x += 1
        n.location = (self.x * 180, 0)
        for k, v in props.items():
            setattr(n, k, v)
        return n

    def connect(self, value, socket):
        if isinstance(value, bpy.types.NodeSocket):
            self.nt.links.new(value, socket)
        else:
            socket.default_value = value

    def op(self, operation, a, b=None, clamp=False):
        n = self.new('ShaderNodeMath', operation=operation, use_clamp=clamp)
        self.connect(a, n.inputs[0])
        if b is not None:
            self.connect(b, n.inputs[1])
        return n.outputs[0]

    def mix(self, fac, a, b, blend='MIX'):
        n = self.new('ShaderNodeMix', data_type='RGBA', blend_type=blend)
        self.connect(fac, _socket(n.inputs, "Factor", 'VALUE'))
        self.connect(a, _socket(n.inputs, "A", 'RGBA'))
        self.connect(b, _socket(n.inputs, "B", 'RGBA'))
        return _socket(n.outputs, "Result", 'RGBA')

    def attr(self, name):
        return self.new('ShaderNodeAttribute', attribute_name=name).outputs["Fac"]

    def noise(self, scale, w, detail=4.0):
        n = self.new('ShaderNodeTexNoise', noise_dimensions='4D')
        n.inputs["Scale"].default_value = scale
        n.inputs["Detail"].default_value = detail
        n.inputs["W"].default_value = w
        return n.outputs["Fac"]

    def principled(self, color, roughness, coat=0.0, normal=None, coat_roughness=0.03):
        b = self.new('ShaderNodeBsdfPrincipled')
        self.connect(color, b.inputs["Base Color"])
        b.inputs["Roughness"].default_value = roughness
        for coat_name in ("Coat Weight", "Clearcoat"):     # 4.x+ / 3.x
            if coat_name in b.inputs:
                b.inputs[coat_name].default_value = coat
                break
        for coat_rough in ("Coat Roughness", "Clearcoat Roughness"):
            if coat_rough in b.inputs:
                b.inputs[coat_rough].default_value = coat_roughness
                break
        if normal is not None:
            self.connect(normal, b.inputs["Normal"])
        out = self.new('ShaderNodeOutputMaterial')
        self.nt.links.new(b.outputs["BSDF"], out.inputs["Surface"])
        return b


def ripening_stops(p: PepperParams):
    """Colour stops [(ripeness, display HSV)] from young green to overripe."""
    young, immature = IMMATURE_HSV.get(p.color, IMMATURE_HSV["default"])
    mature = (p.hue, p.saturation, p.value)
    over = (p.hue - 0.006, min(1.0, p.saturation * 1.03), p.value * 0.78)
    return [(0.2, young), (0.48, immature), *TURNING_HSV[p.color], (1.0, mature), (1.2, over)]


def ripeness_color(p: PepperParams, ripeness=None):
    """Linear RGBA of the skin at a ripeness (default the pepper's own)."""
    r = p.ripeness if ripeness is None else ripeness
    stops = [(t, _rgb(*hsv)) for t, hsv in ripening_stops(p)]
    if r <= stops[0][0]:
        return stops[0][1]
    for (t0, c0), (t1, c1) in zip(stops, stops[1:]):
        if r <= t1:
            f = (r - t0) / (t1 - t0)
            return tuple(a + (b - a) * f for a, b in zip(c0, c1))
    return stops[-1][1]


def build_skin_material(p: PepperParams, name="Pepper_skin"):
    mat = bpy.data.materials.new(name)
    nb = _Nodes(mat)
    w = (p.seed % 10000) * 0.37

    scar = _rgb(0.17, 0.5, 0.12)
    spot = _rgb(0.08, 0.7, 0.12)

    # Local ripeness: the side facing ripen_dir (towards the light, away from
    # the plant) is ahead. On top of that, large areas ripen at their own pace
    # (a low-frequency noise over the direction from the centre, so whole
    # sides and lobes are ahead or behind), and a soft noise keeps the edges
    # between them from being too regular. A mid-ripe fruit is then partly
    # red, partly brown and partly still greenish, with smooth blends between.
    # Fully green or fully ripe fruits look even, because the noise only moves
    # the colour along a flat stretch of the ramp.
    coord = nb.new('ShaderNodeTexCoord')
    unit = nb.new('ShaderNodeVectorMath', operation='NORMALIZE')
    nb.connect(coord.outputs["Object"], unit.inputs[0])
    side = nb.new('ShaderNodeVectorMath', operation='DOT_PRODUCT')
    nb.connect(unit.outputs["Vector"], side.inputs[0])
    side.inputs[1].default_value = Vector(p.ripen_dir).normalized()
    local = nb.op('ADD', nb.op('MULTIPLY', side.outputs["Value"], p.ripen_side), p.ripeness)

    patchy = min(max(p.green_patches, 0.0), 1.0)
    areas = nb.new('ShaderNodeTexNoise', noise_dimensions='4D')
    areas.inputs["Scale"].default_value = 1.3
    areas.inputs["Detail"].default_value = 1.0
    areas.inputs["W"].default_value = w + 1.9
    nb.connect(unit.outputs["Vector"], areas.inputs["Vector"])
    local = nb.op('ADD', local, nb.op('MULTIPLY', nb.op('SUBTRACT', areas.outputs["Fac"], 0.5),
                                      0.2 + 1.0 * patchy))
    edges = nb.noise(3.0, w + 3.1, detail=1.0)                          # soft, uneven edges
    local = nb.op('ADD', local, nb.op('MULTIPLY', nb.op('SUBTRACT', edges, 0.5),
                                      0.25 * (1.0 + patchy)))

    lo, hi = RIPENESS_RANGE
    ramp = nb.new('ShaderNodeValToRGB')
    ramp.color_ramp.interpolation = 'B_SPLINE'          # smooth blend through the stops, no kinks
    nb.connect(nb.op('MULTIPLY', nb.op('SUBTRACT', local, lo), 1.0 / (hi - lo)), ramp.inputs["Fac"])
    stops = ripening_stops(p)
    els = ramp.color_ramp.elements
    els[0].position, els[0].color = 0.0, _rgb(*stops[0][1])
    els[1].position, els[1].color = 1.0, _rgb(*stops[-1][1])
    for t, hsv in stops[1:-1]:
        els.new((t - lo) / (hi - lo)).color = _rgb(*hsv)
    col = ramp.outputs["Color"]

    # slight uneven tone
    mottle = nb.op('MULTIPLY', nb.noise(5.0, w, detail=1.0), 0.5)
    col = nb.mix(mottle, col, (0.8, 0.8, 0.8, 1.0), 'MULTIPLY')

    # darker creases, a little more towards the top
    cr = nb.op('MULTIPLY', nb.attr("crease"), p.crease_darkening * 1.4, clamp=True)
    col = nb.mix(cr, col, (0.3, 0.3, 0.3, 1.0), 'MULTIPLY')

    # blossom-end scar
    col = nb.mix(nb.attr("blossom"), col, scar)

    # brown blemishes
    if p.blemish > 0:
        vor = nb.new('ShaderNodeTexVoronoi', voronoi_dimensions='4D')
        vor.inputs["Scale"].default_value = 9.0
        vor.inputs["W"].default_value = w + 7.7
        spots = nb.op('MULTIPLY', nb.op('SUBTRACT', 0.06 + 0.1 * p.blemish, vor.outputs["Distance"]),
                      60.0, clamp=True)
        keep = nb.op('MULTIPLY', nb.op('SUBTRACT', nb.noise(3.0, w + 11.3), 0.62 - 0.2 * p.blemish),
                     10.0, clamp=True)
        col = nb.mix(nb.op('MULTIPLY', spots, keep), col, spot)

    bump = nb.new('ShaderNodeBump')
    bump.inputs["Strength"].default_value = p.bump_strength
    # broad, soft undulation rather than fine grain
    nb.connect(nb.noise(18.0, w + 1.7, detail=0.0), bump.inputs["Height"])

    # overripe skin loses some of its gloss
    over = min(max(p.ripeness - 1.0, 0.0) / 0.2, 1.0)
    nb.principled(col, p.roughness + 0.15 * over, p.coat * (1.0 - 0.4 * over),
                  bump.outputs["Normal"], p.coat_roughness)
    mat.diffuse_color = ripeness_color(p)
    return mat


def build_stem_material(p: PepperParams, name="Pepper_stem"):
    mat = bpy.data.materials.new(name)
    nb = _Nodes(mat)
    rng = random.Random(p.seed + 2)
    h = rng.uniform(0.25, 0.3)
    base = _rgb(h, rng.uniform(0.6, 0.8), rng.uniform(0.22, 0.32))
    alt = _rgb(h - 0.03, 0.55, 0.3)
    col = nb.mix(nb.noise(8.0, (p.seed % 10000) * 0.21), base, alt)
    nb.principled(col, rng.uniform(0.4, 0.6))
    mat.diffuse_color = base
    return mat


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def remove_collection(name):
    """Delete a collection and the meshes/materials of its objects (for re-runs)."""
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


def render_test(n=9, preset="bell", seed=None, filepath=None, resolution=1000):
    """Render n random peppers of a preset with random ripeness, in a grid
    sorted from least to most ripe, each labelled with its ripeness. Builds
    its own camera and lights in the "PepperTest" collection.
    Returns (fruits, filepath)."""
    import os
    filepath = filepath or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                        "renders", "pepper_test.png")
    remove_collection("PepperTest")
    coll = bpy.data.collections.new("PepperTest")
    bpy.context.scene.collection.children.link(coll)

    gen = PepperGenerator(preset, seed=seed)
    lo, hi = PEPPER_TYPES[preset].get("ripeness", RIPENESS_RANGE)
    ripeness = sorted(gen.rng.uniform(lo, hi) for _ in range(n))
    cols = math.ceil(math.sqrt(n))
    rows = math.ceil(n / cols)
    gap = 0.14

    label_mat = bpy.data.materials.new("PepperTest_label")
    label_mat.diffuse_color = (0.02, 0.02, 0.02, 1.0)
    fruits = []
    for i, r in enumerate(ripeness):
        # the riper side faces the camera's left, so both sides show
        fruit = gen.create_random(f"PepperTest_{i}", coll, ripeness=r, ripen_dir=(-0.7, -0.7, 0.0))
        x = (i % cols - (cols - 1) / 2) * gap
        z = ((rows - 1) / 2 - i // cols) * gap * 1.25
        fruit.location = (x, 0.0, z)
        fruits.append(fruit)

        text = bpy.data.curves.new(f"PepperTest_label_{i}", 'FONT')
        text.body = f"{r:.2f}  {fruit['pepper']['color']}"
        text.size = 0.014
        text.align_x = 'CENTER'
        text.materials.append(label_mat)
        label = bpy.data.objects.new(text.name, text)
        label.location = (x, 0.0, z - fruit["pepper"]["height"] / 2 - 0.035)
        label.rotation_euler = (math.pi / 2, 0.0, 0.0)          # face the camera (-Y)
        coll.objects.link(label)

    scene = bpy.context.scene
    cam = bpy.data.objects.new("PepperTest_cam", bpy.data.cameras.new("PepperTest_cam"))
    cam.data.lens = 50
    cam.location = (0.0, -max(cols, rows * 1.25) * gap * 2.4, 0.0)
    cam.rotation_euler = (math.pi / 2, 0.0, 0.0)
    coll.objects.link(cam)
    for name, rot, energy in (("key", (0.9, 0.0, -0.8), 3.0), ("fill", (1.2, 0.0, 1.3), 1.0)):
        sun = bpy.data.objects.new(f"PepperTest_{name}", bpy.data.lights.new(f"PepperTest_{name}", 'SUN'))
        sun.rotation_euler = rot
        sun.data.energy = energy
        coll.objects.link(sun)

    world = bpy.data.worlds.get("PepperTest_world") or bpy.data.worlds.new("PepperTest_world")
    world.color = (0.35, 0.35, 0.35)
    scene.world = world
    scene.camera = cam
    engines = bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items.keys()
    scene.render.engine = next(e for e in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE", "CYCLES") if e in engines)
    scene.render.resolution_x = scene.render.resolution_y = resolution
    scene.render.resolution_percentage = 100
    scene.render.filepath = filepath
    bpy.ops.render.render(write_still=True)
    print(f"Rendered {n} {preset} peppers (seed {gen.seed}) to {filepath}")
    for f in fruits:
        print(f"  {f.name}: ripeness {f['pepper']['ripeness']:.2f}, {f['pepper']['color']}")
    return fruits, filepath


# --------------------------------------------------------------------------
# Example: a row of random peppers per preset
# --------------------------------------------------------------------------


if __name__ == "__main__":
    remove_collection("Peppers")
    coll = bpy.data.collections.new("Peppers")
    bpy.context.scene.collection.children.link(coll)

    render_test(n = 12)
    


