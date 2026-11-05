"""
Randomized pepper plants for Blender (bpy): stems, leaves and fruits.

Stem-wise approach (see ToDo.txt), built on stem.py, leaf.py and pepper.py:
    1. Create a stem                    StemGenerator.sample("main")
    2. Add nodes to the stem            Stem.plan_nodes / place_nodes (spacing,
                                        phyllotaxis, splits)
    3. Each node becomes an offshoot, a leaf, a fruit or nothing, drawn from
       PlantParams.offspring for the stem's depth:
           single node  one of OFFSHOOT / LEAF / FRUIT / NONE; an offshoot
                        usually keeps its leaf too (leaf_with_offshoot), and
                        is more likely low on a stem (offshoot_low_bias)
           split node   the fork always grows on; a fruit may hang in it
                        (fork_fruit), like the one flower per fork of Capsicum
           tip node     terminal bud, a small cluster of young leaves
    4. Offshoots are stems themselves -> back to step 2, down to max_depth.

Leaves and fruits are placed after all stems have grown, fruits first, at
nodes picked with a bias towards the bottom of the plant (fruit_low_bias): each
fruit tries a few poses and keeps the first one that clears the stems, the
other fruits and the ground. Side shoots fruit more often than the main stem
and their fruits may hang closer together (offshoot_fruit_spacing). Leaves then avoid the fruits. Leaves are older
(bigger, darker, more damaged) low on the plant and young at the top.

Every part is parented to the stem it grows from, and all stems to the main
stem, so Plant.location moves the whole plant. Parts carry obj["plant_part"]
("stem" / "leaf" / "fruit") and a unique pass_index for instance masks;
label_fn() maps them to class ids for bbox.export_bboxes.

Run from Blender's Text Editor (Alt+P) or "Blender: run script".
"""
import sys
import os
# Fixing script finding due to blender PY module issues
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.append(script_dir)
import math
import random
from dataclasses import asdict, dataclass, field, fields

import bpy # pyright: ignore[reportMissingModuleSource]
from mathutils import Matrix, Quaternion, Vector # pyright: ignore[reportMissingModuleSource]
from mathutils.kdtree import KDTree # pyright: ignore[reportMissingModuleSource]

from stem import STEM_TYPES, Bounds, Stem, StemGenerator, build_stem_material
from leaf import LeafGenerator, leaf_geometry
from pepper import PepperGenerator, pepper_geometry, remove_collection
from collision import geometry_tree, mesh_tree, trees_overlap

OFFSHOOT = "OFFSHOOT"
LEAF = "LEAF"
FRUIT = "FRUIT"
NONE = "NONE"

UP = Vector((0.0, 0.0, 1.0))

# Class ids for bbox.export_bboxes(class_names=PART_NAMES, label_fn=label_fn)
PART_NAMES = ("fruit", "leaf")
PART_CLASSES = {name: i for i, name in enumerate(PART_NAMES)}


def label_fn(obj):
    return PART_CLASSES.get(obj.get("plant_part"), 0)


# --------------------------------------------------------------------------
# Parameters
# --------------------------------------------------------------------------

@dataclass
class PlantParams:
    # Stems
    stem_preset: str = "main"
    max_depth: int = 2                  # 0 = only the main stem
    stem: dict = field(default_factory=dict)   # StemParams overrides for the main stem,
                                               # e.g. {"length": 0.5, "bounds": Bounds(z=(0, 0.6))}
    offshoot_length: tuple = (0.4, 0.7)        # side shoot length, fraction of its parent stem
    node_densify: tuple = (0.55, 0.8)          # internodes shrink to (1 - x) at the top -> bushier top

    # Step 3: offspring type -> weight, per stem depth (the last is reused deeper)
    offspring: tuple = (
        {OFFSHOOT: 0.45, LEAF: 0.35, FRUIT: 0.12, NONE: 0.08},   # main stem
        {OFFSHOOT: 0.2, LEAF: 0.45, FRUIT: 0.25, NONE: 0.1},     # offshoots
        {LEAF: 0.6, FRUIT: 0.25, NONE: 0.15},                    # offshoots of offshoots
    )
    offshoot_low_bias: float = 1.5      # OFFSHOOT weight x (1 + this) at a stem's base, x 1 at its top
    leaf_with_offshoot: float = 0.7     # chance an offshoot node keeps its leaf
    fork_fruit: float = 0.5             # chance of a fruit hanging in a fork
    tip_leaves: tuple = (2, 5)          # young leaves around each terminal bud
    top_leaves: float = 0.7             # chance of a second leaf at a node, times height fraction ** 2

    # Leaves
    leaf_species: str = "pepper"
    leaf_scale: float = 1.35            # size factor on the species' leaf and petiole length
    leaf_resolution: float = 1.0        # factor on the species' leaf mesh rows and columns
                                        # (0.5 = about a quarter of the faces)
    leaf_materials: tuple = (8, 4)      # shared leaf materials: (age bins, variants per bin),
                                        # None = one material per leaf (slow, see leaf.shared_leaf_material)
    leaf_angle: tuple = (0.9, 1.4)      # angle from the stem [rad]
    leaf_max_rise: tuple = (0.25, 0.6)  # max angle above the horizontal, drawn per leaf [rad]
    leaf_roll: float = 0.25             # random roll about the midrib [rad]
    age_jitter: float = 0.12            # leaf age = 1 - height fraction + noise

    # Fruits
    fruit_preset: str = "bell"
    fruit_color: str = "red"            # ripe colour of this cultivar
    ripeness: float = 0.7               # mean fruit ripeness (pepper.py scale, 0.2 .. 1.2)
    ripeness_spread: float = 0.15       # random spread per fruit
    ripeness_gradient: float = 0.3      # lower (older) fruits are this much riper than the top
    fruit_tilt: tuple = (0.35, 1.0)     # fruit top leaning back to the stem [rad]
    fruit_min_height: float = 0.25      # no fruits below this fraction of plant height
    fruit_low_bias: float = 1.0         # 0 = fruits at any height, higher = more of them low on the plant
    fruit_spacing: float = 0.12         # min distance between the nodes of two fruits [m]
    offshoot_fruit_spacing: float = 0.05  # the same for fruits on side shoots, which bunch closer
    max_fruits: int = 6
    ground: float = 0.0                 # soil height, fruits stay above it

    # Size
    max_height: float = None            # whole plant incl. leaves [m]; stems stop below it,
                                        # and the plant is scaled down if leaves still stick out

    seed: int = 0


# Presets: (min, max) is sampled uniformly, {option: weight} is a weighted
# choice, and a plain value is used as-is (always, for the fields in _AS_IS).
PLANT_TYPES = {
    "bell_pepper": dict(
        max_depth={1: 1, 2: 3}, leaf_with_offshoot=(0.5, 0.9), fork_fruit=(0.3, 0.7),
        fruit_preset="bell", fruit_color="red",
        ripeness=(0.35, 1.1), max_fruits=(2, 6),
    ),
}

_AS_IS = {"stem", "offspring"}


@dataclass
class Site:
    """A node and what grows from it (decided while the stems grow)."""
    stem: Stem
    node: object                # stem.StemNode
    kinds: list                 # LEAF / FRUIT / "TIP"
    direction: Vector           # outward direction for the leaf or fruit


# --------------------------------------------------------------------------
# Plant
# --------------------------------------------------------------------------

class Plant:
    """A generated plant: the stem tree plus the leaf and fruit objects on it."""

    def __init__(self, params: PlantParams, root: Stem):
        self.params = params
        self.root = root
        self.leaves = []
        self.fruits = []

    @property
    def obj(self):
        """The main stem object, parent of everything else."""
        return self.root.obj

    @property
    def stems(self):
        return list(self.root.walk())

    @property
    def location(self):
        return self.obj.location

    @location.setter
    def location(self, value):
        self.obj.location = value

    def objects(self):
        return [s.obj for s in self.stems] + self.leaves + self.fruits


# --------------------------------------------------------------------------
# Generator
# --------------------------------------------------------------------------

class PlantGenerator:
    """Samples random PlantParams and grows plants with stems, leaves and fruits."""

    def __init__(self, preset="bell_pepper", seed=None, overrides=None, pass_index_start=1):
        if isinstance(preset, str):
            preset = PLANT_TYPES[preset]
        self.ranges = {**preset, **(overrides or {})}
        self.seed = seed if seed is not None else random.randrange(2 ** 31)
        self.rng = random.Random(self.seed)
        self.next_index = pass_index_start      # unique pass_index across all plants

    # ---------------------------------------------------------------- params

    def _draw(self, f, v):
        if f.name in _AS_IS:
            return v
        if isinstance(v, dict):
            options, weights = zip(*v.items())
            return self.rng.choices(options, weights=weights)[0]
        if isinstance(v, tuple) and f.type not in (tuple, "tuple"):
            lo, hi = v
            return self.rng.randint(int(lo), int(hi)) if f.type in (int, "int") else self.rng.uniform(lo, hi)
        return v

    def sample(self, **overrides):
        """Draw one random PlantParams. Keyword overrides are used as-is."""
        kw = {f.name: self._draw(f, self.ranges[f.name])
              for f in fields(PlantParams) if f.name in self.ranges}
        kw.update(overrides)
        kw.setdefault("seed", self.rng.randrange(2 ** 31))
        return PlantParams(**kw)

    def create_random(self, name="Plant", collection=None, placement=None, obstacles=None, **overrides):
        return self.create(self.sample(**overrides), name, collection, placement, obstacles)

    # ----------------------------------------------------------------- build

    def create(self, params: PlantParams, name="Plant", collection=None, placement=None, obstacles=None):
        """Grow the plant and link it as objects. Returns a Plant.

        placement: where the plant ends up (Matrix, rotation + translation), default the origin
        obstacles: collision.Obstacles (room, plants grown before) that stems steer around
                   and leaves / peppers must not cut into; None = only the plant's own parts
        """
        collection = collection or bpy.context.scene.collection
        p = params
        self.p = p
        self.placement = placement if placement is not None else Matrix.Identity(4)
        self.obstacles = obstacles
        self.env = obstacles.local(self.placement) if obstacles is not None else None
        self.prng = random.Random(p.seed)                   # plant-level decisions
        stem_types = {k: {**v, "child_length": p.offshoot_length, "node_densify": p.node_densify}
                      for k, v in STEM_TYPES.items()}
        self.stem_gen = StemGenerator(seed=self.prng.randrange(2 ** 31), presets=stem_types)
        self.leaf_gen = LeafGenerator(p.leaf_species, seed=self.prng.randrange(2 ** 31),
                                      shared_materials=p.leaf_materials)
        self.fruit_gen = PepperGenerator(p.fruit_preset, seed=self.prng.randrange(2 ** 31))

        # 1-4. Stems, deciding the offspring of every node on the way
        self.sites = []
        stem_kw = dict(p.stem)
        if p.max_height is not None and "bounds" not in stem_kw:
            # leaves and tip leaves reach about this far above the stem tops
            stem_kw["bounds"] = Bounds(z=(-math.inf, p.max_height - 0.12))
        root_params = self.stem_gen.sample(p.stem_preset, max_depth=p.max_depth, **stem_kw)
        root = self._grow(root_params, [])
        plant = Plant(p, root)

        mat = build_stem_material(f"{name}_stem_mat", random.Random(root_params.seed))
        self.stem_gen._link(root, name, collection, mat, None)
        for stem in root.walk():
            stem.obj["plant_part"] = "stem"
        root.obj["plant"] = {k: v for k, v in asdict(p).items() if k not in _AS_IS and v is not None}

        # Leaves and fruits, fruits first so leaves can make room for them
        self._index_stems(root)
        # exact meshes (world space) for the collision tests of peppers and leaves
        self.root, self.stem_trees = root, None     # {name: tree}, built on first use
        self.fruit_trees, self.leaf_trees = [], []  # leaves: (node id, tree)
        self.fruit_spheres = []     # (centre, radius)
        # as many fruits as growth decided on, but moved to nodes picked with a
        # bias towards the bottom of the plant; a node that gets a fruit loses its leaf.
        # Fruits keep fruit_spacing apart (offshoot_fruit_spacing on side shoots),
        # unless that leaves too few (second pass).
        n_fruits = min(p.max_fruits, sum(FRUIT in s.kinds for s in self.sites))
        order = self._fruit_order()
        fruited, placed = set(), []
        for relax in (False, True):
            for site in order:
                if len(plant.fruits) >= n_fruits:
                    break
                pos = site.node.position
                spacing = (0.0 if relax else
                           p.fruit_spacing if site.stem.params.depth == 0 else p.offshoot_fruit_spacing)
                if id(site) in fruited or any((pos - q).length < spacing for q in placed):
                    continue
                fruit = self._add_fruit(site, f"{name}_fruit_{len(plant.fruits)}", collection)
                if fruit is not None:
                    plant.fruits.append(fruit)
                    fruited.add(id(site))
                    placed.append(pos)
        for site in self.sites:
            had_fruit = FRUIT in site.kinds
            site.kinds = [k for k in site.kinds if k not in (FRUIT, LEAF)] + (
                [FRUIT] if id(site) in fruited else
                [LEAF] if (had_fruit or LEAF in site.kinds) and site.node.kind == "single" else [])
        for site in self.sites:
            if LEAF in site.kinds:
                leaf = self._add_leaf(site, site.direction, f"{name}_leaf_{len(plant.leaves)}", collection)
                if leaf is not None:
                    plant.leaves.append(leaf)
                # the crown is crowded: upper nodes often carry a second leaf on the other side
                if self.prng.random() < p.top_leaves * self._height_frac(site.node.position) ** 2:
                    d = Quaternion(site.node.tangent, math.pi + self.prng.gauss(0, 0.5)) @ site.direction
                    leaf = self._add_leaf(site, d, f"{name}_leaf_{len(plant.leaves)}", collection)
                    if leaf is not None:
                        plant.leaves.append(leaf)
            if "TIP" in site.kinds:
                plant.leaves += self._add_tip_leaves(site, name, len(plant.leaves), collection)

        if p.max_height is not None:
            bpy.context.view_layer.update()
            top = max((o.matrix_world @ Vector(c)).z for o in plant.objects() for c in o.bound_box)
            if top > p.max_height:
                plant.obj.scale = (p.max_height / top,) * 3
        plant.obj.matrix_basis = self.placement @ plant.obj.matrix_basis
        return plant

    # ---------------------------------------------------------------- growth

    def _grow(self, params, obstacles):
        """Grow a stem and decide what grows from each of its nodes."""
        p, rng = self.p, self.prng
        stem = Stem(params, obstacles, env=self.env)
        obstacles.extend(stem.points)
        depth = params.depth
        weights = dict(p.offspring[min(depth, len(p.offspring) - 1)])
        if depth >= params.max_depth:
            weights.pop(OFFSHOOT, None)

        for node in stem.nodes:
            if node.kind == "split":
                # the fork always grows on, sometimes with a fruit hanging in it
                for d, share in zip(node.directions, node.shares):
                    self._grow_child(stem, node, d, share, obstacles)
                if rng.random() < p.fork_fruit:
                    self.sites.append(Site(stem, node, [FRUIT], self._fork_out(node)))
            elif node.kind == "tip":
                self.sites.append(Site(stem, node, ["TIP"], node.tangent.copy()))
            else:
                d = node.directions[0]
                w = dict(weights)
                if OFFSHOOT in w:       # side shoots are more likely low on the stem
                    w[OFFSHOOT] *= 1.0 + p.offshoot_low_bias * (1.0 - min(node.s / params.length, 1.0))
                kind = rng.choices(list(w), weights=list(w.values()))[0]
                if kind == OFFSHOOT and self._grow_child(stem, node, d, None, obstacles):
                    if rng.random() < p.leaf_with_offshoot:
                        # the shoot grows in the leaf axil: leaf turned a bit aside
                        turn = rng.choice((-1, 1)) * rng.uniform(0.7, 1.2)
                        self.sites.append(Site(stem, node, [LEAF], Quaternion(node.tangent, turn) @ d))
                elif kind == OFFSHOOT:
                    self.sites.append(Site(stem, node, [LEAF], d.copy()))   # too short to grow
                elif kind in (LEAF, FRUIT):
                    self.sites.append(Site(stem, node, [kind], d.copy()))
        return stem

    def _grow_child(self, stem, node, d, share, obstacles):
        cp = self.stem_gen.child_params(stem, node, d, share)
        if cp is None:
            return False
        node.children.append(self._grow(cp, obstacles))
        return True

    def _fork_out(self, node):
        """Fruit in a fork hangs to the open side, away from the child stems."""
        mean = sum(node.directions, Vector((0, 0, 0)))
        out = -Vector((mean.x, mean.y, 0.0))
        if out.length < 1e-3:
            a = self.prng.uniform(0, 2 * math.pi)
            out = Vector((math.cos(a), math.sin(a), 0.0))
        return out.normalized()

    # ------------------------------------------------------------- placement

    def _index_stems(self, root):
        """KD-tree of all stem centre-line points with their radii, for collisions."""
        pts, self.stem_radii = [], []
        for stem in root.walk():
            step = stem.params.step_size
            for i, co in enumerate(stem.points):
                pts.append(co)
                self.stem_radii.append(stem.radius_at(i * step))
        self.stem_tree = KDTree(len(pts))
        for i, co in enumerate(pts):
            self.stem_tree.insert(co, i)
        self.stem_tree.balance()
        self.max_stem_radius = max(self.stem_radii)
        zs = [co.z for co in pts]
        self.z_range = (min(zs), max(zs))

    def _fruit_order(self):
        """Nodes that can carry a fruit (fruit and leaf nodes, forks with a fruit),
        in a random order weighted towards the bottom: weight (1 - h) ** fruit_low_bias,
        h = height between fruit_min_height (0) and the top (1)."""
        p, rng = self.p, self.prng
        keyed = []
        for site in self.sites:
            if not (FRUIT in site.kinds or (LEAF in site.kinds and site.node.kind == "single")):
                continue
            hf = self._height_frac(site.node.position)
            if hf < p.fruit_min_height:
                continue
            h = (hf - p.fruit_min_height) / max(1.0 - p.fruit_min_height, 1e-6)
            w = max((1.0 - h) ** p.fruit_low_bias, 0.02)
            keyed.append((rng.random() ** (1.0 / w), id(site), site))   # weighted order (Efraimidis-Spirakis)
        return [site for *_, site in sorted(keyed, key=lambda k: k[0], reverse=True)]

    def _height_frac(self, pos):
        lo, hi = self.z_range
        return (pos.z - lo) / max(hi - lo, 1e-6)

    def _hits_stems(self, centre, radius):
        for _, i, d in self.stem_tree.find_range(centre, radius + self.max_stem_radius):
            if d < radius + self.stem_radii[i]:
                return True
        return False

    def _stem_trees(self):
        """Exact stem meshes in world space (while growing, the stems sit at the plant
        origin with identity transforms, so placement takes them to the world)."""
        if self.stem_trees is None:
            self.stem_trees = {s.obj.name: mesh_tree(s.obj, self.placement) for s in self.root.walk()}
        return self.stem_trees

    def _fruit_collides(self, body):
        """Pepper body (geometry_tree, world space) against this plant's stems and
        peppers, the room and the plants grown before. Keeps the tree when it is free."""
        if (any(trees_overlap(body, t) for t in self._stem_trees().values())
                or any(trees_overlap(body, t) for t in self.fruit_trees)
                or (self.obstacles is not None and self.obstacles.overlaps(body))):
            return True
        self.fruit_trees.append(body)
        return False

    def _leaf_collides(self, body, site):
        """Leaf (geometry_tree, world space) against this plant's stems (not the one it
        grows from, nor shoots from the same node), peppers and leaves of other nodes,
        the room and the plants grown before. Keeps the tree when it is free."""
        node = site.node
        skip = {site.stem.obj.name} | {c.obj.name for c in node.children}
        if (any(trees_overlap(body, t) for n, t in self._stem_trees().items() if n not in skip)
                or any(trees_overlap(body, t) for t in self.fruit_trees)
                or any(trees_overlap(body, t) for nid, t in self.leaf_trees if nid != id(node))
                or (self.obstacles is not None and self.obstacles.overlaps(body))):
            return True
        self.leaf_trees.append((id(node), body))
        return False

    def _hits_fruits(self, centre, radius):
        return any((centre - c).length < radius + r for c, r in self.fruit_spheres)

    def _next_index(self, obj):
        obj.pass_index = self.next_index
        self.next_index += 1

    def _add_fruit(self, site, name, collection):
        """Hang a pepper from the node: stem tip at the node, body out and down.
        Returns None if no pose clears the stems, other fruits and the ground."""
        p, rng = self.p, self.prng
        node = site.node
        ripeness = (p.ripeness + p.ripeness_gradient * (0.5 - self._height_frac(node.position))
                    + rng.gauss(0, p.ripeness_spread))
        fp = self.fruit_gen.sample(color=p.fruit_color, ripeness=min(max(ripeness, 0.2), 1.2))
        radius = 0.5 * fp.width
        tip_est = Vector((0.0, 0.0, fp.height * (0.5 - fp.top_dip) + fp.stem_length))

        out = Vector((site.direction.x, site.direction.y, 0.0))
        if out.length < 1e-3:
            out = node.normal.copy()
        out.normalize()
        attach = node.position + out * node.radius

        tries = 12
        geometry = None         # the same pepper in every try, only the pose changes
        for k in range(tries):
            u = k / (tries - 1)
            h = Quaternion(UP, rng.gauss(0, 0.6 * u)) @ out
            a = p.fruit_tilt[0] + (p.fruit_tilt[1] - p.fruit_tilt[0]) * u + rng.gauss(0, 0.05)
            axis = UP * math.cos(a) - h * math.sin(a)       # fruit +Z, top leaning back to the stem
            rot = UP.rotation_difference(axis).to_matrix() @ Matrix.Rotation(rng.uniform(0, 2 * math.pi), 3, 'Z')
            centre = attach - rot @ tip_est
            if centre.z - 0.5 * fp.height < p.ground:
                continue
            if self._hits_stems(centre, radius) or self._hits_fruits(centre, radius):
                continue
            if geometry is None:
                geometry = pepper_geometry(fp)
            (verts, faces, _), (_, _, tip) = geometry
            basis = Matrix.Translation(attach - rot @ tip) @ rot.to_4x4()
            # exact test (boxy shoulders vs stems, room, ...) before anything is built:
            # removing objects again is slow in a full scene
            if self._fruit_collides(geometry_tree(verts, faces, self.placement @ basis)):
                continue
            fp.ripen_dir = tuple(rot.transposed() @ h)     # side away from the plant ripens first
            fruit = self.fruit_gen.create(fp, name, collection, geometry)
            fruit.matrix_basis = basis
            fruit.parent = site.stem.obj
            fruit["plant_part"] = "fruit"
            self._next_index(fruit)
            for child in fruit.children:            # the pepper's own stem and calyx
                child["plant_part"] = "fruit_stem"
                self._next_index(child)
            self.fruit_spheres.append((attach - rot @ tip, radius))
            return fruit
        return None

    def _sample_leaf(self, age):
        """LeafParams at a given age, still scaled by LeafGenerator's age rules
        (an "age" keyword override would switch those off)."""
        ranges = self.leaf_gen.ranges
        old = ranges.get("age")
        ranges["age"] = (age, age)
        try:
            return self.leaf_gen.sample()
        finally:
            if old is None:
                del ranges["age"]
            else:
                ranges["age"] = old

    def _add_leaf(self, site, direction, name, collection, angle=None, age=None):
        """Leaf with its petiole base on the stem surface, growing out along
        direction (tilted to angle from the stem), top side facing up."""
        p, rng = self.p, self.prng
        node = site.node
        t = node.tangent
        if age is None:
            age = 1.0 - self._height_frac(node.position) + rng.gauss(0, p.age_jitter)
        lp = self._sample_leaf(min(max(age, 0.0), 1.0))
        lp.length *= p.leaf_scale
        lp.petiole_length *= p.leaf_scale
        lp.rows = max(round(lp.rows * p.leaf_resolution), 8)
        lp.cols_per_side = max(round(lp.cols_per_side * p.leaf_resolution), 2)
        reach = lp.petiole_length + lp.length
        droop = lp.droop
        # the swollen petiole base stays narrower than the stem it grows from, and
        # starts deep enough that its widest ring is hidden inside the stem
        stem_r = node.radius
        lp.petiole_radius = min(lp.petiole_radius, 0.7 * stem_r)
        lp.petiole_swell = min(lp.petiole_swell, max(0.85 * stem_r / lp.petiole_radius - 1.0, 0.0))
        rb = lp.petiole_radius * (1.0 + lp.petiole_swell)
        sink = min(0.8 * stem_r, 0.95 * math.sqrt(max(stem_r ** 2 - rb ** 2, 0.0)))

        radial = direction - t * direction.dot(t)
        if radial.length < 1e-6:
            radial = node.normal.copy()
        radial.normalize()

        for k in range(6):
            r = Quaternion(t, rng.gauss(0, 0.35 * k)) @ radial
            a = angle if angle is not None else rng.uniform(*p.leaf_angle)
            y = (t * math.cos(a) + r * math.sin(a)).normalized()
            # leaves hold their blades near level: tilt down to at most leaf_max_rise
            # above the horizontal, same compass direction
            rise = rng.uniform(*p.leaf_max_rise)
            if y.z > math.sin(rise):
                h = Vector((y.x, y.y, 0.0))
                if h.length < 1e-3:
                    h = Vector((r.x, r.y, 0.0))
                if h.length > 1e-6:
                    y = h.normalized() * math.cos(rise) + UP * math.sin(rise)
            base = node.position + y * sink
            if any(self._hits_fruits(base + y * (reach * f), 0.25 * lp.length * lp.width_ratio)
                   for f in (0.3, 0.6, 1.0)):
                continue
            hint = UP if abs(y.dot(UP)) < 0.95 else r
            z = (hint - y * hint.dot(y)).normalized()
            z = Quaternion(y, rng.gauss(0, p.leaf_roll)) @ z
            x = y.cross(z)
            rot = Matrix((x, y, z)).transposed()            # columns: leaf X, Y (midrib), Z (top)
            # gravity bends the leaf by its component across the leaf:
            # full sag when level, little when pointing up or down
            lp.droop = droop * math.sqrt(max(1.0 - y.dot(UP) ** 2, 0.0))
            geometry = leaf_geometry(lp)
            basis = Matrix.Translation(base) @ rot.to_4x4()
            # exact test before the leaf is built, else try another direction
            if self._leaf_collides(geometry_tree(geometry[0], geometry[1], self.placement @ basis), site):
                continue
            leaf = self.leaf_gen.create(lp, name, collection, geometry)
            leaf.matrix_basis = basis
            leaf.parent = site.stem.obj
            leaf["plant_part"] = "leaf"
            self._next_index(leaf)
            return leaf
        return None

    def _add_tip_leaves(self, site, name, first, collection):
        """Small young leaves fanning out around a terminal bud."""
        p, rng = self.p, self.prng
        n = rng.randint(*p.tip_leaves)
        a0 = rng.uniform(0, 2 * math.pi)
        leaves = []
        for i in range(n):
            d = Quaternion(site.node.tangent, a0 + 2 * math.pi * i / n + rng.gauss(0, 0.3)) @ site.node.normal
            leaf = self._add_leaf(site, d, f"{name}_leaf_{first + len(leaves)}", collection,
                                  angle=rng.uniform(0.6, 1.1), age=rng.uniform(0.0, 0.15))
            if leaf is not None:
                leaves.append(leaf)
        return leaves


# --------------------------------------------------------------------------
# Example: a row of random plants, one per preset
# --------------------------------------------------------------------------



if __name__ == "__main__":         # only when run directly, not when main.py imports it
    from scene_reset import full_reset
    full_reset()
    remove_collection("Plants")
    coll = bpy.data.collections.new("Plants")
    bpy.context.scene.collection.children.link(coll)

    for i, preset in enumerate(PLANT_TYPES):
        gen = PlantGenerator(preset)
        plant = gen.create_random(f"Plant_{i}", coll)
        plant.location = (i * 0.6 - 0.6, 0.0, 0.0)
        print(f"{preset}: {len(plant.stems)} stems, {len(plant.leaves)} leaves, "
                f"{len(plant.fruits)} fruits, seed {gen.seed}")
