"""
Randomized plant stem generator for Blender (bpy).

Stem-wise approach - create the stem and work out from there:
    1. Create a stem
    2. Add nodes to the stem
         - 3D spacing constraints (along the stem, around it, and in world space)
         - probabilities for the number of nodes
    3. Each node becomes an off shoot, leaf, fruit (or nothing)
         - probabilities for stem -> offspring type
    4. Off shoots are stems themselves -> back to step 2
         - with their own off shoot -> offspring probabilities

Settings are given per depth level: levels[0] is the main stem, levels[1] the
off shoots growing from it, levels[2] off shoots of off shoots, and so on
(the last level is reused for anything deeper).

Run from Blender's Text Editor (Alt+P) or:  blender --python plant_stem.py
Requires Blender 3.0+.
"""
## 1.Libs ---------------------------------------------------------#
import sys
import os
# Fixing script finding due to blender PY module issues
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.append(script_dir)
import blendVSC_test as shelf
from scene_reset import full_reset
from camera import Camera
import bpy # pyright: ignore[reportMissingModuleSource]
import numpy as np


import bisect
import math
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import bmesh # pyright: ignore[reportMissingModuleSource]
from mathutils import Matrix, Quaternion, Vector # pyright: ignore[reportMissingModuleSource]

OFFSHOOT = "OFFSHOOT"
LEAF = "LEAF"
FRUIT = "FRUIT"
NONE = "NONE"
OFFSPRING_TYPES = (OFFSHOOT, LEAF, FRUIT, NONE)


# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------

@dataclass
class SpacingConstraints:
    """Where nodes may be placed on a stem (step 2)."""

    # Along the stem
    start_margin: float = 0.15      # fraction of stem length kept bare at the base
    end_margin: float = 0.05        # fraction kept bare at the tip
    min_gap: float = 0.08           # minimum arc-length distance between nodes (BU)
    gap_jitter: float = 0.3         # +- fraction of random variation on the gaps

    # Around the stem
    phyllotaxis_angle: float = 137.5          # degrees between consecutive nodes
    angle_jitter: float = 15.0                # +- degrees
    elevation_range: tuple = (35.0, 70.0)     # degrees between stem and offspring

    # In world space (3D)
    min_node_distance_3d: float = 0.05   # min distance to nodes on *other* stems
    clearance_probe: float = 0.25        # test point this far out along the offspring direction
    min_probe_distance_3d: float = 0.15  # min distance between any two test points
    max_attempts: int = 12               # re-rolls of the angle before a node is dropped


@dataclass
class StemLevel:
    """Settings for every stem at one depth level."""

    # Shape
    length: tuple = (2.0, 3.0)
    length_falloff: float = 0.5   # off shoots near the parent's tip get shorter (0 = off)
    base_radius: float = 0.04
    tip_radius: float = 0.005
    radius_ratio: float = 0.6     # off shoot base radius relative to parent radius at the node
    segments: int = 24
    wander: float = 6.0           # std-dev of random bend per segment, degrees
    tropism: float = 0.05         # pull per segment: + grows up, - droops

    # Step 2: number of nodes -> probability weight
    node_count: dict = field(default_factory=lambda: {4: 1, 5: 2, 6: 2, 7: 1})
    spacing: SpacingConstraints = field(default_factory=SpacingConstraints)

    # Step 3: offspring type -> probability weight
    offspring: dict = field(default_factory=lambda: {
        OFFSHOOT: 0.35, LEAF: 0.5, FRUIT: 0.1, NONE: 0.05})

    # Sizes of what grows on this stem
    leaf_size: tuple = (0.15, 0.3)
    fruit_size: tuple = (0.03, 0.06)


# --------------------------------------------------------------------------
# Generated structure (plain data, no Blender objects yet)
# --------------------------------------------------------------------------

@dataclass(eq=False)
class Stem:
    depth: int
    points: list            # list[Vector], centre line
    radii: list             # list[float], one per point
    reference: Vector = field(repr=False)   # stable "zero angle" direction around the stem
    parent_node: Optional["Node"] = field(default=None, repr=False)
    nodes: list = field(default_factory=list, repr=False)

    def __post_init__(self):
        self.cumulative = [0.0]
        for a, b in zip(self.points, self.points[1:]):
            self.cumulative.append(self.cumulative[-1] + (b - a).length)

    @property
    def length(self):
        return self.cumulative[-1]

    def sample(self, distance):
        """Position, tangent and radius at an arc-length distance along the stem."""
        d = min(max(distance, 0.0), self.length)
        i = bisect.bisect_right(self.cumulative, d) - 1
        i = min(max(i, 0), len(self.points) - 2)
        seg = self.cumulative[i + 1] - self.cumulative[i]
        f = (d - self.cumulative[i]) / seg if seg > 0 else 0.0
        a, b = self.points[i], self.points[i + 1]
        radius = self.radii[i] + (self.radii[i + 1] - self.radii[i]) * f
        return a.lerp(b, f), (b - a).normalized(), radius

    def frame_reference(self, tangent):
        """The stem's reference direction made perpendicular to the local tangent."""
        ref = self.reference - tangent * self.reference.dot(tangent)
        if ref.length < 1e-6:
            ref = tangent.orthogonal()
        return ref.normalized()


@dataclass(eq=False)
class Node:
    stem: Stem = field(repr=False)
    distance: float          # arc length along its stem
    t: float                 # 0..1 along its stem
    position: Vector
    tangent: Vector
    direction: Vector        # direction the offspring grows in
    stem_radius: float
    kind: str = NONE
    size: float = 0.0
    roll: float = 0.0        # random roll (degrees) for leaves
    child: Optional[Stem] = field(default=None, repr=False)


# --------------------------------------------------------------------------
# Generator
# --------------------------------------------------------------------------

class PlantStemGenerator:
    """Grows a random plant stem by stem, then builds it in Blender."""

    def __init__(self, levels=None, max_depth=3, seed=None, max_stems=150):
        self.levels = list(levels) if levels else [StemLevel()]
        self.max_depth = max_depth        # main stem is depth 0
        self.max_stems = max_stems        # safety cap on total stems
        self.seed = seed if seed is not None else random.randrange(2 ** 31)
        self.rng = random.Random(self.seed)
        self.root: Optional[Stem] = None
        self.stems: list = []
        self._placed: list = []           # (stem, node position, probe point)

    def level(self, depth):
        return self.levels[min(depth, len(self.levels) - 1)]

    # ---------------------------------------------------------------- growth

    def generate(self, direction=(0.0, 0.0, 1.0)):
        """Grow the whole plant as data. Same seed -> same plant."""
        self.rng = random.Random(self.seed)
        self.stems, self._placed = [], []

        # 1. Create a stem
        self.root = self._create_stem(Vector((0, 0, 0)), Vector(direction), depth=0)

        # Breadth-first, so the main stem claims its space before its off shoots do
        queue = deque([self.root])
        while queue:
            stem = queue.popleft()
            lvl = self.level(stem.depth)

            # 2. Add nodes to the stem
            self._add_nodes(stem)

            # 3. Decide what grows from each node
            for node in stem.nodes:
                node.kind = self._choose_offspring(stem.depth)

                if node.kind == OFFSHOOT:
                    # 4. An off shoot is a new stem -> back to step 2 when dequeued
                    node.child = self._create_offshoot(node)
                    queue.append(node.child)
                elif node.kind == LEAF:
                    node.size = self.rng.uniform(*lvl.leaf_size)
                    node.roll = self.rng.uniform(-25.0, 25.0)
                elif node.kind == FRUIT:
                    node.size = self.rng.uniform(*lvl.fruit_size)

        return self.root

    def _create_stem(self, origin, direction, depth, length_scale=1.0, base_radius=None):
        lvl = self.level(depth)
        rng = self.rng
        up = Vector((0, 0, 1))

        segments = max(2, lvl.segments)
        length = rng.uniform(*lvl.length) * length_scale
        step = length / segments

        d = direction.normalized()
        points = [origin.copy()]
        for _ in range(segments):
            # random bend around an axis perpendicular to the current direction
            axis = d.orthogonal().normalized()
            axis.rotate(Quaternion(d, rng.uniform(0.0, 2.0 * math.pi)))
            d = Quaternion(axis, math.radians(rng.gauss(0.0, lvl.wander))) @ d
            # tropism: lean towards (or away from) up
            d = (d + up * lvl.tropism).normalized()
            points.append(points[-1] + d * step)

        r0 = base_radius if base_radius is not None else lvl.base_radius
        r1 = min(lvl.tip_radius, r0 * 0.9)
        radii = [r0 + (r1 - r0) * i / segments for i in range(segments + 1)]

        stem = Stem(depth=depth, points=points, radii=radii,
                    reference=direction.normalized().orthogonal().normalized())
        self.stems.append(stem)
        return stem

    def _create_offshoot(self, node):
        depth = node.stem.depth + 1
        lvl = self.level(depth)
        scale = max(0.05, 1.0 - lvl.length_falloff * node.t)
        base_radius = min(lvl.base_radius, node.stem_radius * lvl.radius_ratio)
        child = self._create_stem(node.position, node.direction, depth, scale, base_radius)
        child.parent_node = node
        return child

    def _add_nodes(self, stem):
        lvl = self.level(stem.depth)
        sp = lvl.spacing
        rng = self.rng

        start = stem.length * sp.start_margin
        end = stem.length * (1.0 - sp.end_margin)
        usable = end - start
        if usable <= 0:
            return

        counts, weights = zip(*lvl.node_count.items())
        wanted = rng.choices(counts, weights=weights)[0]
        if wanted <= 0:
            return

        ideal_gap = usable / wanted
        s = start + rng.uniform(0.0, 0.5) * ideal_gap
        azimuth = rng.uniform(0.0, 360.0)

        while len(stem.nodes) < wanted and s <= end:
            pos, tangent, radius = stem.sample(s)

            direction = None
            for attempt in range(sp.max_attempts):
                spread = sp.angle_jitter * (1 + attempt)   # widen the search on retries
                az = azimuth + rng.uniform(-spread, spread)
                elev = rng.uniform(*sp.elevation_range)
                candidate = self._direction(stem, tangent, az, elev)
                if self._has_clearance(stem, pos, candidate, sp):
                    direction = candidate
                    break

            if direction is not None:
                node = Node(stem=stem, distance=s, t=s / stem.length, position=pos,
                            tangent=tangent, direction=direction, stem_radius=radius)
                stem.nodes.append(node)
                self._placed.append((stem, pos, pos + direction * sp.clearance_probe))

            azimuth += sp.phyllotaxis_angle
            gap = ideal_gap * rng.uniform(1.0 - sp.gap_jitter, 1.0 + sp.gap_jitter)
            s += max(sp.min_gap, gap)

    def _direction(self, stem, tangent, azimuth_deg, elevation_deg):
        side = Quaternion(tangent, math.radians(azimuth_deg)) @ stem.frame_reference(tangent)
        e = math.radians(elevation_deg)
        return (tangent * math.cos(e) + side * math.sin(e)).normalized()

    def _has_clearance(self, stem, pos, direction, sp):
        probe = pos + direction * sp.clearance_probe
        for other_stem, other_pos, other_probe in self._placed:
            if other_stem is not stem and (other_pos - pos).length < sp.min_node_distance_3d:
                return False
            if (other_probe - probe).length < sp.min_probe_distance_3d:
                return False
        return True

    def _choose_offspring(self, depth):
        weights = {k: max(0.0, self.level(depth).offspring.get(k, 0.0)) for k in OFFSPRING_TYPES}
        if depth >= self.max_depth or len(self.stems) >= self.max_stems:
            weights[OFFSHOOT] = 0.0
        if sum(weights.values()) <= 0:
            return NONE
        kinds = list(weights)
        return self.rng.choices(kinds, weights=[weights[k] for k in kinds])[0]

    # ---------------------------------------------------------------- report

    def summary(self):
        counts = {k: 0 for k in OFFSPRING_TYPES}
        for stem in self.stems:
            for node in stem.nodes:
                counts[node.kind] += 1
        deepest = max((s.depth for s in self.stems), default=0)
        return (f"seed={self.seed}  stems={len(self.stems)}  depth={deepest}  "
                f"leaves={counts[LEAF]}  fruits={counts[FRUIT]}  "
                f"offshoots={counts[OFFSHOOT]}  empty={counts[NONE]}")

    # ---------------------------------------------------------------- Blender

    def build(self, name="Plant", location=(0.0, 0.0, 0.0), collection=None):
        """Create Blender objects for the generated plant. Returns the root empty."""
        if self.root is None:
            self.generate()

        if collection is None:
            collection = bpy.data.collections.new(name)
            bpy.context.scene.collection.children.link(collection)

        root_obj = bpy.data.objects.new(name, None)
        root_obj.empty_display_size = 0.2
        collection.objects.link(root_obj)

        stem_mat = _material(f"{name}_Stem", (0.20, 0.35, 0.08, 1.0))
        leaf_mat = _material(f"{name}_Leaf", (0.10, 0.45, 0.06, 1.0))
        fruit_mat = _material(f"{name}_Fruit", (0.75, 0.08, 0.05, 1.0))
        leaf_mesh = _make_leaf_mesh(f"{name}_Leaf", leaf_mat)
        fruit_mesh = _make_fruit_mesh(f"{name}_Fruit", fruit_mat)

        def add(obj, matrix=None):
            collection.objects.link(obj)
            obj.parent = root_obj
            if matrix is not None:
                obj.matrix_basis = matrix

        for i, stem in enumerate(self.stems):
            add(_make_stem_object(stem, f"{name}_Stem_{i:03d}", stem_mat))

            for j, node in enumerate(stem.nodes):
                if node.kind == LEAF:
                    q = node.direction.to_track_quat('Y', 'Z')
                    q = Quaternion(node.direction, math.radians(node.roll)) @ q
                    loc = node.position + node.direction * node.stem_radius
                    s = node.size
                    obj = bpy.data.objects.new(f"{name}_Leaf_{i:03d}_{j:02d}", leaf_mesh)
                    add(obj, Matrix.LocRotScale(loc, q, Vector((s, s, s))))

                elif node.kind == FRUIT:
                    s = node.size
                    loc = (node.position
                           + node.direction * (node.stem_radius + s * 0.5)
                           + Vector((0.0, 0.0, -s * 0.6)))     # hangs a little
                    obj = bpy.data.objects.new(f"{name}_Fruit_{i:03d}_{j:02d}", fruit_mesh)
                    add(obj, Matrix.LocRotScale(loc, Quaternion(), Vector((s, s, s * 1.15))))

        root_obj.location = location
        return root_obj


# --------------------------------------------------------------------------
# Blender helpers
# --------------------------------------------------------------------------

def _material(name, color):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.diffuse_color = color
    try:
        if mat.node_tree is None:     # Blender < 5 needs nodes switched on
            mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf:
            bsdf.inputs["Base Color"].default_value = color
    except (AttributeError, KeyError, TypeError):
        pass
    return mat


def _make_stem_object(stem, name, material):
    cu = bpy.data.curves.new(name, 'CURVE')
    cu.dimensions = '3D'
    cu.twist_mode = 'MINIMUM'
    cu.bevel_depth = 1.0          # actual radius = bevel_depth * point radius
    cu.bevel_resolution = 3
    cu.use_fill_caps = True
    cu.materials.append(material)

    spline = cu.splines.new('POLY')
    spline.points.add(len(stem.points) - 1)
    for p, co, r in zip(spline.points, stem.points, stem.radii):
        p.co = (co.x, co.y, co.z, 1.0)
        p.radius = r
    spline.use_smooth = True

    return bpy.data.objects.new(name, cu)


def _make_leaf_mesh(name, material, rows=8):
    """Unit leaf pointing along +Y, face up (+Z), slight fold and droop."""
    verts = [(0.0, 0.0, 0.0)]
    for i in range(1, rows):
        y = i / rows
        w = 0.35 * math.sin(math.pi * y) ** 0.7
        droop = -0.25 * y * y
        verts += [(-w, y, droop - 0.15 * w), (0.0, y, droop), (w, y, droop - 0.15 * w)]
    tip = len(verts)
    verts.append((0.0, 1.0, -0.25))

    faces = [(0, 2, 1), (0, 3, 2)]
    for i in range(rows - 2):
        a, b = 1 + 3 * i, 4 + 3 * i
        faces.append((a, a + 1, b + 1, b))
        faces.append((a + 1, a + 2, b + 2, b + 1))
    last = 1 + 3 * (rows - 2)
    faces += [(last, last + 1, tip), (last + 1, last + 2, tip)]

    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.materials.append(material)
    return me


def _make_fruit_mesh(name, material):
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=10, radius=1.0)
    bm.to_mesh(me)
    bm.free()
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.materials.append(material)
    return me


def remove_collection(name):
    """Delete a previously built plant (handy when re-running the script)."""
    coll = bpy.data.collections.get(name)
    if coll is None:
        return
    for obj in list(coll.objects):
        data = obj.data
        bpy.data.objects.remove(obj, do_unlink=True)
        if data is not None and data.users == 0:
            if isinstance(data, bpy.types.Curve):
                bpy.data.curves.remove(data)
            elif isinstance(data, bpy.types.Mesh):
                bpy.data.meshes.remove(data)
    bpy.data.collections.remove(coll)


# --------------------------------------------------------------------------
# Example
# --------------------------------------------------------------------------

if __name__ == "__main__":
    main_stem = StemLevel(
        length=(2.5, 3.5), base_radius=0.05, segments=30, wander=4.0, tropism=0.08,
        node_count={6: 1, 7: 2, 8: 2, 9: 1},
        spacing=SpacingConstraints(start_margin=0.2, end_margin=0.08, min_gap=0.15),
        # main stem -> offspring
        offspring={OFFSHOOT: 0.45, LEAF: 0.45, FRUIT: 0.0, NONE: 0.10},
        leaf_size=(0.25, 0.4),
    )
    offshoot = StemLevel(
        length=(0.9, 1.5), length_falloff=0.6, base_radius=0.025, radius_ratio=0.6,
        segments=16, wander=9.0, tropism=0.05,
        node_count={3: 1, 4: 2, 5: 1},
        spacing=SpacingConstraints(start_margin=0.2, min_gap=0.08, elevation_range=(30.0, 60.0)),
        # off shoot -> offspring
        offspring={OFFSHOOT: 0.25, LEAF: 0.5, FRUIT: 0.2, NONE: 0.05},
        leaf_size=(0.18, 0.3), fruit_size=(0.04, 0.07),
    )
    twig = StemLevel(
        length=(0.3, 0.6), length_falloff=0.4, base_radius=0.012, radius_ratio=0.7,
        segments=8, wander=12.0, tropism=-0.02,
        node_count={2: 1, 3: 2},
        spacing=SpacingConstraints(start_margin=0.25, min_gap=0.05, elevation_range=(25.0, 55.0),
                                   clearance_probe=0.15, min_probe_distance_3d=0.08),
        # off shoot of off shoot -> offspring (no further branching)
        offspring={OFFSHOOT: 0.0, LEAF: 0.6, FRUIT: 0.35, NONE: 0.05},
        leaf_size=(0.12, 0.2), fruit_size=(0.03, 0.05),
    )

    remove_collection("Plant")
    gen = PlantStemGenerator(levels=[main_stem, offshoot, twig], max_depth=2, seed=46)
    gen.generate()
    gen.build("Plant")
    print(gen.summary())