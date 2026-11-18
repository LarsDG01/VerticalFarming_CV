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
    droop: float = 0.0             # sag under gravity (local -Z), whole leaf incl. petiole:
                                   # tip angle = droop * (total length / 0.15 m) ** 1.5 rad
    twist: float = 0.0             # rotation about the midrib, radians, base -> tip
    side_bend: float = 0.0         # midrib bends sideways (fraction of length)
    blade_angle: float = 0.15      # blade raised vs. petiole, radians
    ruffle_amp: float = 0.0        # wavy edge, fraction of half width
    ruffle_freq: float = 6.0       # waves per leaf length (roughly)
    noise_amp: float = 0.01        # overall lumpiness, fraction of length

    # Petiole (leaf stalk)
    petiole_length: float = 0.015
    petiole_radius: float = 0.0012
    petiole_swell: float = 0.35    # extra radius where it joins the stem (pulvinus), fraction
    petiole_swell_length: float = 3.0  # how fast that thickening tapers off, in petiole radii
    midrib_extent: float = 0.6     # the petiole runs on under the blade as a raised midrib,
                                   # tapering out over this fraction of the blade length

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

    # Surface finish. Damage amounts <= 0 mean none, so presets can start
    # their ranges below 0 to leave a share of the leaves clean.
    vein_curve: float = 1.6        # >1: laterals arch up towards the tip near the margin
    vein_secondary: float = 0.25   # fine vein network between the laterals
    vein_relief: float = 0.5       # veins sunken on top, raised underneath
    vein_color_shift: float = 0.04 # veins paler and yellower than the blade
    base_tint: float = 0.15        # lighter, yellower towards the petiole
    underside_lighten: float = 0.35
    underside_desat: float = 0.3
    underside_roughness: float = 0.7
    gloss: float = 0.3             # waxy cuticle (clear coat)
    gloss_roughness: float = 0.2
    sheen: float = 0.1             # soft velvet glow at grazing angles
    necrosis: float = 0.0          # 0 none -> 1 dry brown margin and tip
    spots: float = 0.0             # 0 none -> 1 many small spots
    dust: float = 0.0              # dull film on the upper side

    # Detail
    vein_offset: float = 0.0       # left/right laterals shifted: 0 opposite .. 1 alternate
    vein_jitter: float = 0.0       # uneven vein spacing and slight wiggle
    vein_depth: float = 0.0        # laterals pressed into the mesh, fraction of length
    pucker: float = 0.0            # blade bulges up between the laterals
    blister: float = 0.0           # small random bumps on the blade
    edge_wave: float = 0.0         # regular waves along the margin, fraction of half width
    edge_waves: float = 6.0        # waves per side
    edge_curl: float = 0.0         # margin rolled down (+) or up (-)
    margin_noise: float = 0.0      # irregular outline, fraction of width
    base_skew: float = 0.0         # unequal base: one half starts further up (+ left, - right)
    acumen: float = 0.0            # narrow drawn-out tip
    petiole_bend: float = 0.0      # arch of the leaf stalk
    petiole_purple: float = 0.0    # purple (anthocyanin) tint at the stalk base
    age: float = 0.5               # 0 young .. 1 old; with an "age" range, LeafGenerator
                                   # scales size, colour, gloss and damage with it

    # Resolution
    rows: int = 32
    cols_per_side: int = 8

    seed: int = 0


# Ranges per species: (min, max) is sampled, a plain value is used as-is.
# Anything not listed keeps the LeafParams default.
SPECIES = {
    # Bell pepper (Capsicum annuum). Sizes and colours are for a mid-aged leaf;
    # LeafGenerator then scales them with the sampled age.
    "pepper": dict(
        age=(0.0, 1.0),
        length=(0.13, 0.19), width_ratio=(0.38, 0.56), widest_at=(0.33, 0.47),
        fullness=(0.95, 1.45), asymmetry=(-0.08, 0.08), base_skew=(-0.06, 0.06),
        acumen=(0.0, 0.5), margin_noise=(0.0, 0.025),
        fold=(0.05, 0.25), cup=(-0.25, 0.15), curl=(0.05, 0.5), twist=(-0.35, 0.35),
        side_bend=(-0.08, 0.08), blade_angle=(-0.1, 0.4), droop=(0.25, 0.6),
        edge_wave=(0.0, 0.08), edge_waves=(3.0, 8.0), edge_curl=(-0.05, 0.2),
        ruffle_amp=(0.0, 0.05), ruffle_freq=(4.0, 7.0), noise_amp=(0.006, 0.02),
        vein_depth=(0.001, 0.003), pucker=(0.0, 0.22), blister=(0.0, 0.6),
        petiole_length=(0.025, 0.075), petiole_radius=(0.0016, 0.0028), petiole_bend=(-0.3, 0.6),
        petiole_swell=(0.8, 1.2), petiole_swell_length=(1.5, 2.5), midrib_extent=(0.5, 0.8),
        petiole_purple=(-0.6, 0.6),
        hue=(0.26, 0.33), saturation=(0.6, 0.88), value=(0.16, 0.3), mottle=(0.03, 0.12),
        vein_count=(5, 9), vein_slope=(0.55, 0.95), vein_strength=(0.25, 0.5), vein_curve=(1.3, 2.4),
        vein_offset=(0.0, 0.6), vein_jitter=(0.05, 0.3),
        vein_secondary=(0.12, 0.35), vein_relief=(0.4, 0.9), vein_color_shift=(0.02, 0.07),
        midrib_width=(0.04, 0.08), base_tint=(0.05, 0.3),
        underside_lighten=(0.25, 0.5), underside_desat=(0.2, 0.4), underside_roughness=(0.6, 0.8),
        yellowing=(-0.15, 0.2), necrosis=(-0.2, 0.2), spots=(-0.25, 0.25),
        dust=(0.0, 0.15), gloss=(0.15, 0.35), gloss_roughness=(0.1, 0.25), sheen=(0.03, 0.15),
        roughness=(0.28, 0.45), translucency=(0.15, 0.32), rows=96, cols_per_side=24,
    ),
}


# --------------------------------------------------------------------------
# Generator
# --------------------------------------------------------------------------

class LeafGenerator:
    """Samples random LeafParams for a species and builds leaf objects.

    shared_materials: (age bins, variants per bin) to share a few materials between
    all leaves of the species (see shared_leaf_material), None = one per leaf."""

    def __init__(self, species="pepper", seed=None, overrides=None, shared_materials=None):
        self.species = species if isinstance(species, str) else "custom"
        if isinstance(species, str):
            species = SPECIES[species]
        self.ranges = {**species, **(overrides or {})}
        self.shared_materials = shared_materials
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
        if "age" in ranges and "age" not in overrides:
            self._apply_age(kw)
        kw["seed"] = self.rng.randrange(2 ** 31)
        return LeafParams(**kw)

    @staticmethod
    def _apply_age(kw):
        """Tie traits to leaf age, as on a real plant: young leaves are small,
        light, yellow-green, very glossy and clean; old leaves are full size,
        darker, duller and collect yellowing, spots and dry edges."""
        age = kw["age"]
        d = LeafParams()
        get = lambda k: kw.get(k, getattr(d, k))
        kw["length"] = get("length") * (0.55 + 0.6 * age)
        kw["petiole_length"] = get("petiole_length") * (0.6 + 0.5 * age)
        kw["petiole_radius"] = get("petiole_radius") * (0.7 + 0.4 * age)
        kw["value"] = get("value") * (1.35 - 0.5 * age)
        kw["hue"] = get("hue") - 0.025 * (1.0 - age)
        kw["saturation"] = get("saturation") * (0.9 + 0.1 * age)
        kw["base_tint"] = get("base_tint") + 0.15 * (1.0 - age)
        kw["gloss"] = get("gloss") * (1.15 - 0.35 * age)
        kw["gloss_roughness"] = get("gloss_roughness") * (0.85 + 0.5 * age)
        kw["translucency"] = get("translucency") * (1.3 - 0.5 * age)
        kw["pucker"] = get("pucker") * (1.2 - 0.4 * age)       # young leaves a bit more crinkled
        for k, w in (("yellowing", 0.25), ("necrosis", 0.25), ("spots", 0.3), ("dust", 0.15)):
            kw[k] = get(k) + w * (2.0 * age - 1.0)

    def create_random(self, name="Leaf", collection=None, **overrides):
        return self.create(self.sample(**overrides), name, collection)

    # ----------------------------------------------------------------- build

    def create(self, p: LeafParams, name="Leaf", collection=None, geometry=None):
        """Build one leaf object from parameters (geometry: leaf_geometry(p), if made already)."""
        mesh = build_leaf_mesh(p, name, geometry)
        mat = (shared_leaf_material(p, self.species, *self.shared_materials) if self.shared_materials
               else build_leaf_material(p, name))
        mesh.materials.append(mat)
        obj = bpy.data.objects.new(name, mesh)
        (collection or bpy.context.scene.collection).objects.link(obj)
        obj["leaf"] = asdict(p)          # parameters as labels / for reproducing it
        # per-leaf inputs of the material: detail scale, and this leaf's colour
        # relative to the leaf the material was made for
        h, s, v = mat["leaf_hsv"]
        obj["leaf_len"] = p.length
        obj["leaf_hue_shift"] = p.hue - h
        obj["leaf_sat_scale"] = p.saturation / s
        obj["leaf_val_scale"] = (p.value / v) ** 2.2     # display -> linear
        return obj


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------

def _half_width(t, p, side, serrate=True, offset=None):
    """Half width of the blade at t (0 base .. 1 tip) on one side (+1/-1)."""
    if t <= 0.0 or t >= 1.0:
        return 0.0
    # unequal base: on one side the blade starts further up the midrib
    if (side < 0) == (p.base_skew > 0) and p.base_skew:
        t = t - abs(p.base_skew) * (1.0 - t)
        if t <= 0.0:
            return 0.0
    # Remap t so the widest point lands at widest_at, then a sine bump.
    a = math.log(0.5) / math.log(min(max(p.widest_at, 0.05), 0.95))
    w = math.sin(math.pi * t ** a) ** p.fullness
    if p.acumen:                         # drawn-out, slightly concave tip
        w *= 1.0 - p.acumen * 0.7 * max(0.0, (t - 0.7) / 0.3) ** 0.8
    if serrate and p.serration_depth > 0 and p.serration_count > 0:
        # Saw teeth pointing towards the tip, faded out near the base.
        phase = (t * p.serration_count) % 1.0
        fade = min(1.0, max(0.0, (t - 0.08) / 0.2))
        w *= 1.0 - p.serration_depth * fade * (1.0 - phase)
    if p.margin_noise and offset is not None:   # slightly irregular outline
        w *= 1.0 + p.margin_noise * noise.noise(Vector((t * 25.0, side * 3.0, 0.0)) + offset)
    w *= 1.0 + p.asymmetry * side
    return 0.5 * p.width_ratio * p.length * w


def _vein_coord(p, t, s, offset):
    """Phase along the lateral veins: a vein runs wherever sin(coord) == 0.
    Shared by the mesh relief and the shader (stored as leaf_vein), so the
    painted veins sit exactly in the pressed-in grooves."""
    k = p.vein_count * math.pi
    a = abs(s)
    c = k * t - k * p.vein_slope * (0.5 * a + 0.5 * a ** p.vein_curve)
    if s < 0:
        c += p.vein_offset * math.pi      # left and right laterals not opposite
    if p.vein_jitter:                     # uneven spacing and slightly wiggly veins
        c += p.vein_jitter * math.pi * noise.noise(Vector((t * 4.0, a * 1.5, 7.0 if s < 0 else 3.0)) + offset)
    return c


def _vein_line(c, s):
    """0 between veins .. 1 on a lateral vein; veins thin out towards the margin."""
    return (1.0 - abs(math.sin(c))) ** (8.0 + 24.0 * abs(s))


def _deform(p, x, y, s, t, wmax, offset, vc=0.0):
    """Bend a flat blade point (x, y) into 3D. Returns (x, y, z)."""
    L = p.length
    a_s = abs(s)
    base_fade = min(1.0, t * 5.0)        # keep the base attached to the petiole

    z = p.fold * abs(x) + p.cup * x * x / wmax
    # midrib sits in a shallow groove on the upper side, fading to the tip
    z -= p.vein_relief * 0.006 * L * math.exp(-(s / 0.12) ** 2) * (1.0 - t) * base_fade
    # laterals pressed in, the blade bulging up between them
    inner = math.sin(math.pi * min(a_s, 1.0))          # 0 at midrib and margin
    z -= p.vein_depth * L * _vein_line(vc, s) * (1.0 - a_s ** 2) * base_fade
    z += p.pucker * 0.012 * L * math.sin(vc) ** 2 * inner * base_fade
    if p.blister:
        z += p.blister * 0.002 * L * noise.noise(Vector((x, y, 0.0)) * (40.0 / L) + offset * 3.0) * inner
    # regular waves along the margin and a rolled-down edge
    if p.edge_wave:
        ph = offset.x if s < 0 else offset.y
        z += p.edge_wave * wmax * a_s ** 3 * math.sin(2 * math.pi * p.edge_waves * t + ph) * math.sin(math.pi * t)
    if p.edge_curl:
        z -= p.edge_curl * wmax * 4.0 * max(0.0, a_s - 0.65) ** 2
    if p.ruffle_amp:
        n = noise.noise(Vector((x, y, 0.0)) * (p.ruffle_freq / L) + offset)
        z += p.ruffle_amp * wmax * a_s ** 3 * n * 1.5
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


def _droop(verts, p, steps=64):
    """Sag the whole leaf (petiole + blade) like a cantilever under its own
    weight: the bend builds up towards the tip, theta(s) ~ 1 - (1 - s/L)^3,
    and a longer leaf sags more. Gravity is local -Z: on the plant leaves
    are turned top side up (plant.py scales droop by how level the leaf is)."""
    total = p.petiole_length + p.length
    tip_angle = min(p.droop * (total / 0.15) ** 1.5, 1.3)
    if tip_angle <= 1e-4:
        return verts

    def theta(s):
        return tip_angle * (1.0 - (1.0 - s / total) ** 3)

    # bent centre line, integrated in steps
    ds = total / steps
    cy, cz = [0.0], [0.0]
    for i in range(steps):
        a = theta((i + 0.5) * ds)
        cy.append(cy[-1] + math.cos(a) * ds)
        cz.append(cz[-1] - math.sin(a) * ds)

    # each vertex keeps its offset from the centre line (x across, z normal),
    # with y as the distance along it
    out = []
    for x, y, z in verts:
        s = min(max(y, 0.0), total)
        f = s / ds
        i = min(int(f), steps - 1)
        f -= i
        py = cy[i] + (cy[i + 1] - cy[i]) * f
        pz = cz[i] + (cz[i + 1] - cz[i]) * f
        a = theta(s)
        c, sn = math.cos(a), math.sin(a)
        extra = y - s                               # beyond the ends: carry on straight
        out.append((x, py + extra * c + z * sn, pz - extra * sn + z * c))
    return out


def leaf_geometry(p: LeafParams):
    """Leaf vertices, faces, uvs and attributes as plain lists (no Blender data yet),
    so a pose can be tested for collisions before the leaf is built."""
    rows = max(p.rows, p.serration_count * 6, 8)
    cps = max(p.cols_per_side, 2)
    wmax = 0.5 * p.width_ratio * p.length
    rng = random.Random(p.seed)
    offset = Vector((rng.uniform(-500, 500), rng.uniform(-500, 500), rng.uniform(-500, 500)))

    verts, uvs = [], []
    attrs = {k: [] for k in ("leaf_t", "leaf_x", "leaf_u", "leaf_edge", "leaf_vein", "leaf_pet")}

    def record(t, x, u, edge, vein, pet):
        for k, v in zip(attrs, (t, x, u, edge, vein, pet)):
            attrs[k].append(v)

    def add(x, y, s, t, edge):
        vc = _vein_coord(p, t, s, offset)
        verts.append(_deform(p, x, y, s, t, wmax, offset, vc))
        uvs.append((0.5 + x / (2.0 * wmax), t))
        record(t, x / wmax, s, edge, vc, 0.0)    # leaf_u: -1..1 across, follows the outline
        return len(verts) - 1

    # Blade: base vertex, grid rows, tip vertex
    base = add(0.0, 0.0, 0.0, 0.0, 0.0)
    grid = []
    for i in range(1, rows):
        t = i / rows
        wl, wr = _half_width(t, p, -1, offset=offset), _half_width(t, p, +1, offset=offset)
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

    # Petiole: tapered stalk from the origin to the blade base, swollen where it
    # joins the stem (pulvinus) and quickly narrowing, with a channel along the
    # top and a slight arch. Rings are denser at the base for a smooth flare.
    if p.petiole_length > 0:
        sides, rings = 10, 16
        swell_len = max(p.petiole_swell_length * p.petiole_radius, 1e-6)

        def petiole_r(f):
            swell = p.petiole_swell * math.exp(-f * p.petiole_length / swell_len)
            return p.petiole_radius * (1.0 - 0.3 * f) * (1.0 + swell)

        ring_ids = []
        for k in range(rings + 1):
            f = (k / rings) ** 1.8
            r = petiole_r(f)
            zc = p.petiole_bend * p.petiole_length * 0.25 * math.sin(math.pi * f)
            ids = []
            for a in range(sides):
                ang = 2.0 * math.pi * a / sides
                c, sn = math.cos(ang), math.sin(ang)
                if sn > 0:                                   # groove on the upper side
                    sn *= 1.0 - 0.5 * math.exp(-(c / 0.35) ** 2)
                verts.append((r * c, f * p.petiole_length, zc + r * sn))
                uvs.append((0.5, 0.0))
                record(0.0, 0.0, 0.0, 0.0, 0.0, 1.0 - 0.9 * f)
                ids.append(len(verts) - 1)
            ring_ids.append(ids)
        # On under the blade: the stalk follows the midrib (same bending as the
        # blade), sinking below it so only a raised rib shows underneath, keeps
        # its thickness for a while and then tapers to a point.
        if p.midrib_extent > 0:
            r_end = petiole_r(1.0)
            dx = 0.01 * wmax

            def midrib(t):
                vc = _vein_coord(p, t, 0.0, offset)
                return Vector(_deform(p, 0.0, t * p.length, 0.0, t, wmax, offset, vc))

            mr = max(round(rows * p.midrib_extent * 0.6), 6)
            for k in range(1, mr + 1):
                u = k / mr                                   # 0 blade base .. 1 rib end
                t = u * p.midrib_extent
                c0 = midrib(t)
                along = (midrib(min(t + 0.01, 1.0)) - midrib(max(t - 0.01, 0.0))).normalized()
                vc = _vein_coord(p, t, 0.0, offset)
                across = (Vector(_deform(p, dx, t * p.length, dx / wmax, t, wmax, offset, vc))
                          - Vector(_deform(p, -dx, t * p.length, -dx / wmax, t, wmax, offset, vc)))
                n = across.cross(along).normalized()         # blade top side
                bx = along.cross(n).normalized()
                r = r_end * (1.0 - u * u) ** 0.8
                centre = c0 - n * r * 0.7 * min(u / 0.15, 1.0)   # sinks in just after the blade base
                if k == mr:                                  # pointed end
                    verts.append(tuple(centre))
                    uvs.append((0.5, t))
                    record(t, 0.0, 0.0, 0.0, 0.0, 0.0)
                    end = len(verts) - 1
                    for a in range(sides):
                        faces.append((ring_ids[-1][a], end, ring_ids[-1][(a + 1) % sides]))
                    break
                ids = []
                for a in range(sides):
                    ang = 2.0 * math.pi * a / sides
                    verts.append(tuple(centre + (bx * math.cos(ang) + n * math.sin(ang)) * r))
                    uvs.append((0.5, t))
                    record(t, 0.0, 0.0, 0.0, 0.0, 0.0)          # coloured like the midrib
                    ids.append(len(verts) - 1)
                ring_ids.append(ids)

        for r0, r1 in zip(ring_ids, ring_ids[1:]):
            for a in range(sides):
                b = (a + 1) % sides
                faces.append((r0[a], r1[a], r1[b], r0[b]))
        # rounded cap closing the base, in case it shows outside a thin stem
        r0 = p.petiole_radius * (1.0 + p.petiole_swell)
        verts.append((0.0, -0.5 * r0, 0.0))
        uvs.append((0.5, 0.0))
        record(0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
        cap = len(verts) - 1
        for a in range(sides):
            faces.append((ring_ids[0][a], ring_ids[0][(a + 1) % sides], cap))

    return _droop(verts, p), faces, uvs, attrs


def build_leaf_mesh(p: LeafParams, name="Leaf", geometry=None):
    """Mesh from leaf_geometry(p) (or the geometry already made for it)."""
    verts, faces, uvs, attrs = geometry or leaf_geometry(p)
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()

    uv = me.uv_layers.new(name="UVMap")
    for loop in me.loops:
        uv.data[loop.index].uv = uvs[loop.vertex_index]

    for attr_name, values in attrs.items():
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


def _input(node, names):
    """First input socket matching one of names (socket names differ between Blender versions)."""
    return next((node.inputs[n] for n in names if n in node.inputs), None)


def build_leaf_material(p: LeafParams, name="Leaf"):
    """Procedural leaf skin. Everything is in object space divided by the leaf
    length, or in the leaf attributes (leaf_t along, leaf_u across, leaf_edge),
    so any leaf size or shape gets the same detail scale.

    The material can be shared between leaves (shared_leaf_material): the leaf
    length, its hue / saturation / value relative to p (object properties set by
    LeafGenerator.create) and the noise seed (Object Info random) come per object.

    Layers: mottled blade with a paler base -> arching lateral veins, a vein
    loop along the margin, a fine areole network -> yellowing, dry necrotic
    margin/tip, spots -> dust (top only). The underside is paler, greyer and
    matte with raised veins; the top has a waxy clear coat. Light passes
    through the blade but less through veins and dead tissue. No insect
    holes or bites: the plants grow in a controlled, pest-free environment.
    """
    mat = bpy.data.materials.new(name)
    if mat.node_tree is None:              # Blender < 5
        mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    nodes.clear()
    rng = random.Random(p.seed + 7)
    pos = [0]                              # running node x position

    def node(kind, y=0, **props):
        pos[0] += 1
        n = nodes.new(kind)
        n.location = (pos[0] * 60, y * 250)
        for k, v in props.items():
            setattr(n, k, v)
        return n

    def connect(value, socket):
        if isinstance(value, bpy.types.NodeSocket):
            links.new(value, socket)
        else:
            socket.default_value = value

    def op(operation, a, b=None, clamp=False):
        n = node('ShaderNodeMath', 0, operation=operation, use_clamp=clamp)
        connect(a, n.inputs[0])
        if b is not None:
            connect(b, n.inputs[1])
        return n.outputs[0]

    def lerp(fac, a, b):                   # float mix
        return op('ADD', a, op('MULTIPLY', fac, op('SUBTRACT', b, a)))

    def mix(fac, a, b, blend='MIX'):
        n = node('ShaderNodeMix', 1, data_type='RGBA', blend_type=blend)
        connect(fac, _socket(n.inputs, "Factor", 'VALUE'))
        connect(a, _socket(n.inputs, "A", 'RGBA'))
        connect(b, _socket(n.inputs, "B", 'RGBA'))
        return _socket(n.outputs, "Result", 'RGBA')

    def remap(value, from_min, from_max, to_min=0.0, to_max=1.0):
        n = node('ShaderNodeMapRange', 0)
        connect(value, n.inputs["Value"])
        n.inputs["From Min"].default_value = from_min
        n.inputs["From Max"].default_value = from_max
        n.inputs["To Min"].default_value = to_min
        n.inputs["To Max"].default_value = to_max
        return n.outputs["Result"]

    def cell_random(vor):
        sep = node('ShaderNodeSeparateColor', -1)
        links.new(vor.outputs["Color"], sep.inputs["Color"])
        return sep.outputs[0]

    def attribute(attr_name, kind='GEOMETRY'):
        return node('ShaderNodeAttribute', 2, attribute_type=kind, attribute_name=attr_name).outputs["Fac"]

    raw = node('ShaderNodeTexCoord', 2).outputs["Object"]
    scaled = node('ShaderNodeVectorMath', 2, operation='SCALE')     # object space in leaf lengths
    links.new(raw, scaled.inputs[0])
    connect(op('DIVIDE', 1.0, attribute("leaf_len", 'OBJECT')), scaled.inputs["Scale"])
    coords = scaled.outputs["Vector"]
    seed = op('MULTIPLY', node('ShaderNodeObjectInfo', 2).outputs["Random"], 3700.0)

    def W(k=0.0):                          # noise seed: per object, plus an offset per layer
        return op('ADD', seed, k) if k else seed

    def noise_tex(scale, w, detail=4.0, vector=None):
        n = node('ShaderNodeTexNoise', -1, noise_dimensions='4D')
        connect(vector or coords, n.inputs["Vector"])
        n.inputs["Scale"].default_value = scale
        n.inputs["Detail"].default_value = detail
        connect(w, n.inputs["W"])
        return n

    def voronoi(scale, w, feature='F1', vector=None):
        n = node('ShaderNodeTexVoronoi', -1, voronoi_dimensions='4D', feature=feature)
        connect(vector or coords, n.inputs["Vector"])
        n.inputs["Scale"].default_value = scale
        connect(w, n.inputs["W"])
        return n

    t = attribute("leaf_t")
    ua = op('ABSOLUTE', attribute("leaf_u"))
    xa = op('ABSOLUTE', attribute("leaf_x"))
    edge = attribute("leaf_edge")
    backside = node('ShaderNodeNewGeometry', 2).outputs["Backfacing"]
    big = noise_tex(8.0, W())                         # broad colour patches
    small = noise_tex(35.0, W(1.3), detail=2.0)       # finer blotching

    # ---- veins (0 blade .. 1 vein)
    # laterals: zeros of sin(leaf_vein), the same vein layout the mesh relief
    # uses (see _vein_coord); they get thinner towards the margin
    coord = attribute("leaf_vein")
    lines = op('POWER', op('SUBTRACT', 1.0, op('ABSOLUTE', op('SINE', coord))),
               op('ADD', op('MULTIPLY', ua, 24.0), 8.0))
    fade = op('MULTIPLY', op('SUBTRACT', 1.0, op('POWER', ua, 3.0)),
              op('SUBTRACT', 1.0, op('POWER', t, 3.0)), clamp=True)
    laterals = op('MULTIPLY', lines, op('MULTIPLY', fade, p.vein_strength))
    # faint loop vein just inside the margin, where the laterals join up
    marginal = op('POWER', op('SUBTRACT', 1.0, op('ABSOLUTE', op('MULTIPLY', op('SUBTRACT', ua, 0.88), 25.0)),
                              clamp=True), 2.0)
    marginal = op('MULTIPLY', marginal, p.vein_strength * 0.4)
    # midrib, tapering towards the tip
    mid_w = op('MULTIPLY', op('SUBTRACT', 1.0, op('MULTIPLY', t, 0.7)), p.midrib_width)
    midrib = op('POWER', op('SUBTRACT', 1.0, op('DIVIDE', xa, mid_w), clamp=True), 2.0)
    # fine network: cell borders of a Voronoi pattern; cell centres are the areoles
    cells = voronoi(45.0, W(2.1), 'DISTANCE_TO_EDGE')
    net = op('MULTIPLY', remap(cells.outputs["Distance"], 0.0, 0.06, 1.0, 0.0),
             op('MULTIPLY', op('SUBTRACT', 1.0, op('POWER', edge, 4.0)), p.vein_secondary))
    areole = remap(cells.outputs["Distance"], 0.03, 0.3)
    # third, finest order of veinlets inside the areoles
    fine = voronoi(130.0, W(6.6), 'DISTANCE_TO_EDGE')
    net = op('MAXIMUM', net, op('MULTIPLY', remap(fine.outputs["Distance"], 0.0, 0.05, 1.0, 0.0),
                                op('MULTIPLY', op('SUBTRACT', 1.0, edge), p.vein_secondary * 0.45)))
    veins = op('MAXIMUM', op('MAXIMUM', midrib, laterals), op('MAXIMUM', marginal, net))

    # ---- colour (upper side)
    h, s, v = p.hue, p.saturation, p.value
    base = _rgb(h, s, v)
    col = mix(big.outputs["Fac"], base, _rgb(h + 0.02, s * 1.05, v * (1.0 - 2.0 * p.mottle)))
    col = mix(op('MULTIPLY', small.outputs["Fac"], 0.5), col, _rgb(h - 0.015, s * 0.9, v * (1.0 + 1.5 * p.mottle)))
    col = mix(op('MULTIPLY', op('POWER', op('SUBTRACT', 1.0, t), 3.0), p.base_tint),
              col, _rgb(h - 0.04, s * 0.8, v * 1.5))
    col = mix(op('MULTIPLY', areole, 0.2), col, _rgb(h + 0.01, s * 1.05, v * 0.8))  # interveinal shading
    vein_col = _rgb(h - p.vein_color_shift, s * 0.65, v * 1.6)
    col = mix(veins, col, vein_col)

    # petiole: lighter green, sometimes purple towards its base
    pet = attribute("leaf_pet")
    col = mix(op('MULTIPLY', pet, 20.0, clamp=True), col, _rgb(h - 0.02, s * 0.7, v * 1.4))
    if p.petiole_purple > 0:
        col = mix(op('MULTIPLY', op('POWER', pet, 3.0), p.petiole_purple), col,
                  _rgb(rng.uniform(0.85, 0.95), 0.55, v * 0.9))

    # this leaf's own colour, relative to p (no change when the material isn't shared)
    tint = node('ShaderNodeHueSaturation', 1)
    links.new(col, tint.inputs["Color"])
    connect(op('ADD', attribute("leaf_hue_shift", 'OBJECT'), 0.5), tint.inputs["Hue"])
    connect(attribute("leaf_sat_scale", 'OBJECT'), tint.inputs["Saturation"])
    connect(attribute("leaf_val_scale", 'OBJECT'), tint.inputs["Value"])
    col = tint.outputs["Color"]

    # yellowing: from the margin inwards, patchy
    if p.yellowing > 0:
        ymask = op('MULTIPLY', op('MULTIPLY', op('POWER', edge, 2.0), p.yellowing * 2.0),
                   op('ADD', big.outputs["Fac"], 0.3), clamp=True)
        col = mix(ymask, col, _rgb(0.13, 0.7, 0.55))

    # necrosis: dry brown tissue at the margin and tip, with a yellow fringe
    dead = 0.0
    if p.necrosis > 0:
        reach = op('ADD', op('ADD', op('MULTIPLY', op('POWER', edge, 3.0), 0.7),
                             op('MULTIPLY', op('POWER', t, 10.0), 0.8)),
                   op('MULTIPLY', op('SUBTRACT', small.outputs["Fac"], 0.5), 0.5))
        lim = 1.0 - p.necrosis
        col = mix(remap(reach, lim - 0.15, lim - 0.02), col, _rgb(0.13, 0.75, 0.55))
        dead = remap(reach, lim - 0.03, lim + 0.03)
        col = mix(dead, col, _rgb(rng.uniform(0.06, 0.09), 0.6, rng.uniform(0.16, 0.26)))

    # spots: small chlorotic (pale) or brown spots, in random Voronoi cells
    if p.spots > 0:
        sv = voronoi(120.0, W(5.5))
        dot = remap(sv.outputs["Distance"], 0.3, 0.18)
        keep = op('MULTIPLY', op('SUBTRACT', cell_random(sv), 1.0 - p.spots * 1.5), 20.0, clamp=True)
        spot_col = _rgb(0.14, 0.5, 0.55) if rng.random() < 0.5 else _rgb(0.07, 0.55, 0.22)
        col = mix(op('MULTIPLY', dot, keep), col, spot_col)

    top = col
    if p.dust > 0:
        top = mix(op('MULTIPLY', small.outputs["Fac"], p.dust), top, (0.45, 0.44, 0.4, 1.0))

    # ---- underside: paler, greyer
    under = node('ShaderNodeHueSaturation', 1)
    under.inputs["Saturation"].default_value = 1.0 - p.underside_desat
    under.inputs["Value"].default_value = 1.0 + p.underside_lighten
    links.new(col, under.inputs["Color"])
    under_col = mix(op('MULTIPLY', veins, 0.6), under.outputs["Color"],
                    _rgb(h - p.vein_color_shift, s * 0.45, v * 2.0))    # veins stand out more below
    color = mix(backside, top, under_col)

    # ---- roughness, gloss
    rough_top = op('ADD', remap(small.outputs["Fac"], 0.2, 0.8, p.roughness * 0.8, p.roughness * 1.25),
                   op('MULTIPLY', dead, 0.4))
    rough_top = op('ADD', rough_top, p.dust * 0.4)
    roughness = lerp(backside, rough_top, p.underside_roughness)
    live_top = op('MULTIPLY', op('SUBTRACT', 1.0, backside), op('SUBTRACT', 1.0, dead))
    coat = op('MULTIPLY', live_top, p.gloss * (1.0 - min(p.dust, 1.0)))

    # ---- bump: veins sunken on top / raised below, plus fine cuticle texture
    side = op('SUBTRACT', op('MULTIPLY', backside, 2.0), 1.0)          # -1 top, +1 below
    vein_bump = node('ShaderNodeBump', -2)
    vein_bump.inputs["Strength"].default_value = min(p.vein_relief * 0.5, 1.0)
    vein_bump.inputs["Distance"].default_value = 0.0003
    relief = op('MAXIMUM', op('MAXIMUM', midrib, laterals), op('MULTIPLY', op('MAXIMUM', marginal, net), 0.3))
    links.new(op('MULTIPLY', relief, side), vein_bump.inputs["Height"])
    micro = noise_tex(2500.0, W(9.1), detail=2.0, vector=raw)     # fixed size in metres
    micro_bump = node('ShaderNodeBump', -2)
    micro_bump.inputs["Strength"].default_value = 0.06
    micro_bump.inputs["Distance"].default_value = 0.0001
    links.new(micro.outputs["Fac"], micro_bump.inputs["Height"])
    links.new(vein_bump.outputs["Normal"], micro_bump.inputs["Normal"])
    normal = micro_bump.outputs["Normal"]

    # ---- shaders
    bsdf = node('ShaderNodeBsdfPrincipled', 1)
    links.new(color, bsdf.inputs["Base Color"])
    links.new(roughness, bsdf.inputs["Roughness"])
    links.new(normal, bsdf.inputs["Normal"])
    connect(coat, _input(bsdf, ("Coat Weight", "Clearcoat")))
    connect(p.gloss_roughness, _input(bsdf, ("Coat Roughness", "Clearcoat Roughness")))
    if "Coat Normal" in bsdf.inputs:
        links.new(normal, bsdf.inputs["Coat Normal"])
    connect(p.sheen, _input(bsdf, ("Sheen Weight", "Sheen")))
    if "Sheen Roughness" in bsdf.inputs:
        bsdf.inputs["Sheen Roughness"].default_value = 0.4

    # light coming through is yellower and brighter; veins and dead tissue block it
    glow = node('ShaderNodeHueSaturation', -1)
    glow.inputs["Hue"].default_value = 0.47
    glow.inputs["Saturation"].default_value = 1.3
    glow.inputs["Value"].default_value = 1.4
    links.new(col, glow.inputs["Color"])
    trans = node('ShaderNodeBsdfTranslucent', -1)
    links.new(glow.outputs["Color"], trans.inputs["Color"])
    links.new(normal, trans.inputs["Normal"])
    amount = op('MULTIPLY', op('MULTIPLY', op('SUBTRACT', 1.0, op('MULTIPLY', veins, 0.6)),
                                op('SUBTRACT', 1.0, dead)), p.translucency)
    surface = node('ShaderNodeMixShader', 0)
    links.new(amount, surface.inputs[0])
    links.new(bsdf.outputs["BSDF"], surface.inputs[1])
    links.new(trans.outputs["BSDF"], surface.inputs[2])
    out = node('ShaderNodeOutputMaterial', 0)
    links.new(surface.outputs["Shader"], out.inputs["Surface"])
    mat.use_backface_culling = False
    mat.diffuse_color = base                # viewport colour
    mat["leaf_hsv"] = (h, s, v)             # the colour leaves using it are relative to
    return mat


_shared = {}        # (species, age bin, variant) -> material, see shared_leaf_material


def shared_leaf_material(p: LeafParams, species="pepper", age_bins=8, variants=4):
    """One of age_bins x variants materials shared by the leaves of a species, made
    from the first leaf that needs it. Leaves of a similar age get the same damage
    and finish (yellowing, spots, gloss...); hue, saturation, value, size and the
    noise pattern stay per leaf. Building a material per leaf is slow and gives
    EEVEE a thousand materials per scene; a scene reset rebuilds the pool."""
    key = (species, min(int(p.age * age_bins), age_bins - 1), p.seed % variants)
    mat = _shared.get(key)
    try:
        if mat is not None and mat.name:        # removed (scene reset) -> ReferenceError
            return mat
    except ReferenceError:
        pass
    mat = _shared[key] = build_leaf_material(p, f"Leaf_{species}_age{key[1]}_{key[2]}")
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
# Example: a grid of random bell pepper leaves
# --------------------------------------------------------------------------

import sys
import os
# Fixing script finding due to blender PY module issues
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.append(script_dir)
import scene_reset
scene_reset.full_reset()
remove_collection("Leaves")
coll = bpy.data.collections.new("Leaves")
bpy.context.scene.collection.children.link(coll)

gen = LeafGenerator("pepper")
index = 1
for row in range(3):
    for i in range(6):
        leaf = gen.create_random(f"pepper_{row}_{i}", coll)
        leaf.location = (i * 0.16 - 0.4, row * 0.25, 0.0)
        leaf.pass_index = index        # unique id -> instance masks (Object Index pass)
        index += 1
print("pepper seed", gen.seed)

# top-down camera: straight above the grid, looking down -Z, framing every leaf
bpy.context.view_layer.update()
corners = [leaf.matrix_world @ Vector(c) for leaf in coll.objects for c in leaf.bound_box]
lo = Vector([min(c[k] for c in corners) for k in range(3)])
hi = Vector([max(c[k] for c in corners) for k in range(3)])
center = (lo + hi) / 2
cam_data = bpy.data.cameras.new("TopCamera")
cam_data.type = 'ORTHO'                         # true top view, no perspective skew
cam_data.ortho_scale = max(hi.x - lo.x, hi.y - lo.y) * 1.1
cam_data.clip_start, cam_data.clip_end = 0.01, 10.0
cam = bpy.data.objects.new("TopCamera", cam_data)
cam.location = (center.x, center.y, hi.z + 1.0)
cam.rotation_euler = (0.0, 0.0, 0.0)            # identity rotation = looking straight down
bpy.context.scene.collection.objects.link(cam)
bpy.context.scene.camera = cam

# light: a sun from above, tilted a little so veins and bumps cast soft shading
sun_data = bpy.data.lights.new("TopSun", type='SUN')
sun_data.energy = 4.0
sun_data.angle = math.radians(5)                # slightly soft shadows
sun = bpy.data.objects.new("TopSun", sun_data)
sun.location = (center.x, center.y, hi.z + 1.5)
sun.rotation_euler = (math.radians(20), math.radians(10), 0.0)
bpy.context.scene.collection.objects.link(sun)
