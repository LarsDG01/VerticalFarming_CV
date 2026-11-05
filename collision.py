"""
Overlap checks between the plant parts and everything else in the scene (bpy BVH trees).

While growing (plant.py, stem.py): Obstacles holds the room and the plants grown
so far. Stems steer around and stop at solid obstacles, leaves and peppers test their
real mesh against everything and try another pose if they cut into something.

resolve_fruit_overlaps() runs after all plants are placed, as a final safety net. Every pepper body is
tested triangle against triangle (BVHTree.overlap) against each mesh whose
bounding box touches it: the other peppers, all stems and leaves (of every plant)
and the room (shelf, slab, pots, lights...). Peppers matter most for the labels, so
    - a leaf that cuts into a pepper is removed, the pepper stays,
    - a pepper that cuts into a stem, another pepper or the room is removed.
Each object's tree is built once, in world space, and only when a pepper is near.

Run from main.py after placing the plants:
    removed = resolve_fruit_overlaps(plants, environment)
"""
import bpy # pyright: ignore[reportMissingModuleSource]
import numpy as np
from mathutils import Vector # pyright: ignore[reportMissingModuleSource]
from mathutils.bvhtree import BVHTree # pyright: ignore[reportMissingModuleSource]


def _mesh_arrays(obj, matrix=None):
    """(vertices (N, 3), triangles (M, 3)) of obj's mesh transformed by matrix
    (default its world matrix, which is only current after a view layer update)."""
    me = obj.data
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    M = np.array(matrix if matrix is not None else obj.matrix_world)
    co = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
    me.calc_loop_triangles()
    tri = np.empty(len(me.loop_triangles) * 3, dtype=np.int32)
    me.loop_triangles.foreach_get("vertices", tri)
    return co, tri.reshape(-1, 3)


def mesh_tree(obj, matrix=None):
    """(BVH tree, (min, max) box) of obj's mesh transformed by matrix (default world)."""
    co, tri = _mesh_arrays(obj, matrix)
    return BVHTree.FromPolygons(co.tolist(), tri.tolist()), (co.min(axis=0), co.max(axis=0))


def geometry_tree(verts, faces, matrix):
    """(BVH tree, (min, max) box) like mesh_tree, but from plain vertices and polygons
    (e.g. leaf.leaf_geometry), so a pose can be tested before the object is built."""
    M = np.array(matrix)
    co = np.asarray(verts, dtype=float) @ M[:3, :3].T + M[:3, 3]
    return BVHTree.FromPolygons(co.tolist(), faces), (co.min(axis=0), co.max(axis=0))


def merged_tree(objs):
    """One world-space (tree, box) for several mesh objects, or None if there are none."""
    cos, tris, offset = [], [], 0
    for o in objs:
        if o.type != 'MESH' or len(o.data.vertices) == 0:
            continue
        co, tri = _mesh_arrays(o)
        cos.append(co)
        tris.append(tri + offset)
        offset += len(co)
    if not cos:
        return None
    co, tri = np.vstack(cos), np.vstack(tris)
    return BVHTree.FromPolygons(co.tolist(), tri.tolist()), (co.min(axis=0), co.max(axis=0))


class VoxelGrid:
    """Which owner (1 .. 32766, or ROOM) has a mesh vertex in each voxel of a box of
    space. Coarser than the BVH trees, but trying the same parts in many poses is
    then only a numpy lookup per pose (used for the copied plants in main.py).

        grid = VoxelGrid(lo, hi, size=0.01)
        grid.add(points, owner)             # (N, 3) world points
        grid.owners(points)                 # owner per point, 0 = free"""

    ROOM = 32767

    def __init__(self, lo, hi, size=0.01):
        self.lo, self.size = np.asarray(lo, dtype=float), size
        self.shape = tuple(int(n) for n in np.ceil((np.asarray(hi, dtype=float) - self.lo) / size))
        self.owner = np.zeros(self.shape, dtype=np.int16)
        self.flat = self.owner.reshape(-1)          # view, for writes by flat index

    def _flat(self, pts):
        ijk = np.floor((pts - self.lo) / self.size).astype(np.int64)
        inside = np.all((ijk >= 0) & (ijk < self.shape), axis=1)
        return np.ravel_multi_index(ijk.T, self.shape, mode='clip'), inside

    def add(self, pts, owner):
        flat, inside = self._flat(pts)
        self.flat[flat[inside]] = owner

    def add_box(self, lo, hi, owner=ROOM):
        a = np.clip(np.floor((np.asarray(lo) - self.lo) / self.size).astype(int), 0, self.shape)
        b = np.clip(np.ceil((np.asarray(hi) - self.lo) / self.size).astype(int), 0, self.shape)
        self.owner[a[0]:b[0], a[1]:b[1], a[2]:b[2]] = owner

    def owners(self, pts):
        flat, inside = self._flat(pts)
        return np.where(inside, self.flat[flat], 0)


def trees_overlap(a, b):
    """True if two (tree, box) pairs from mesh_tree intersect."""
    (ta, (alo, ahi)), (tb, (blo, bhi)) = a, b
    if np.any(alo > bhi) or np.any(blo > ahi):
        return False
    return bool(ta.overlap(tb))


class Obstacles:
    """What a new plant must not grow into, in world space: the room and the plants
    grown before it, one merged tree per group. Solid things (room, stems, peppers)
    block stems; leaves only block other leaves and peppers (a stem doesn't stop for
    a leaf; resolve_fruit_overlaps removes a leaf a later stem cuts through).

        obstacles = Obstacles(room_objects)
        plant = gen.create(params, placement=matrix, obstacles=obstacles)
        obstacles.add_plant(plant)
    """

    def __init__(self, room_objects=()):
        self.solid, self.soft = [], []
        self._add(self.solid, [o for o in room_objects if o.type == 'MESH'])

    @staticmethod
    def _add(group, objs):
        tree = merged_tree(objs)
        if tree is not None:
            group.append(tree)

    def add_plant(self, plant):
        bpy.context.view_layer.update()
        self._add(self.solid, [s.obj for s in plant.stems] + plant.fruits
                  + [c for f in plant.fruits for c in f.children])
        self._add(self.soft, plant.leaves)

    def overlaps(self, tree_box, leaves=True):
        """True if a (tree, box) from mesh_tree cuts into any obstacle."""
        return any(trees_overlap(tree_box, t) for t in self.solid + (self.soft if leaves else []))

    def nearest(self, co, dist):
        """Nearest solid surface point within dist of co, as (location, distance), or None."""
        c, best = np.array(co), None
        for tree, (lo, hi) in self.solid:
            if np.any(c < lo - dist) or np.any(c > hi + dist):
                continue
            loc, _, _, d = tree.find_nearest(co, dist)
            if loc is not None and (best is None or d < best[1]):
                best = (loc, d)
        return best

    def local(self, matrix):
        """The obstacles as seen from a plant growing in its own space (matrix: plant -> world)."""
        return LocalObstacles(self, matrix)


class LocalObstacles:
    """Obstacles queried in plant space, for Stem growth (matrix: rotation + translation)."""

    def __init__(self, obstacles, matrix):
        self.obstacles = obstacles
        self.matrix = matrix
        self.rot_inv = matrix.to_3x3().inverted()

    def push(self, pos, clearance):
        """Unit-ish vector away from the nearest solid surface closer than clearance."""
        w = self.matrix @ pos
        hit = self.obstacles.nearest(w, clearance)
        if hit is None:
            return Vector((0.0, 0.0, 0.0))
        loc, d = hit
        return self.rot_inv @ ((w - loc).normalized() * (1.0 - d / clearance))

    def blocked(self, pos, radius):
        """True if a solid surface is within radius of pos."""
        return self.obstacles.nearest(self.matrix @ pos, radius) is not None


class _Trees:
    """World-space bounding box and BVH tree per mesh object, made on first use."""

    def __init__(self):
        self.trees, self.boxes = {}, {}

    def box(self, obj):
        if obj.name not in self.boxes:
            pts = np.array([obj.matrix_world @ Vector(c) for c in obj.bound_box])
            self.boxes[obj.name] = (pts.min(axis=0), pts.max(axis=0))
        return self.boxes[obj.name]

    def tree(self, obj):
        if obj.name not in self.trees:
            self.trees[obj.name] = mesh_tree(obj)[0]
        return self.trees[obj.name]

    def overlap(self, a, b):
        (alo, ahi), (blo, bhi) = self.box(a), self.box(b)
        if np.any(alo > bhi) or np.any(blo > ahi):
            return False
        return bool(self.tree(a).overlap(self.tree(b)))


def _delete(objs):
    for o in objs:
        bpy.data.objects.remove(o, do_unlink=True)


def _describe(fruit, o, kind, owner, plant):
    """What a pepper hit, for the stats: room, its own (parent) stem, other plant, ..."""
    if kind == "room":
        return "room"
    if owner is not plant:
        return f"other plant's {kind}"
    return "parent stem" if o is fruit.parent else f"own {kind}"


def resolve_fruit_overlaps(plants, environment=()):
    """Final safety net after growing: remove leaves that cut into peppers, peppers that
    cut into anything else, and leaves cut by the room or another plant's stem.

    plants     : plant.Plant objects at their final place (their leaves / fruits
                 lists are updated, so removed parts don't get labels)
    environment: other mesh objects (room, shelf, pots, floor)
    Returns counts: {"fruits": removed peppers, "leaves": leaves removed for peppers,
                     "leaves_cut": leaves removed for stems / room,
                     "by": {what a removed pepper hit: count}}
    """
    bpy.context.view_layer.update()
    trees = _Trees()
    # name -> (object, what it is, plant it belongs to); names stay valid after deletes
    parts = {o.name: (o, "room", None) for o in environment if o.type == 'MESH'}
    for plant in plants:
        for s in plant.stems:
            parts[s.obj.name] = (s.obj, "stem", plant)
        for o in plant.leaves:
            parts[o.name] = (o, "leaf", plant)
        for o in plant.fruits:
            parts[o.name] = (o, "fruit", plant)
            for c in o.children:
                parts[c.name] = (c, "fruit_stem", plant)

    gone = set()
    stats = {"fruits": 0, "leaves": 0, "by": {}}
    for plant in plants:
        for fruit in list(plant.fruits):
            own = {fruit.name} | {c.name for c in fruit.children}
            near = [(n, o, kind, owner) for n, (o, kind, owner) in parts.items()
                    if n not in own and n not in gone]
            # anything solid first: then the pepper goes and its leaves can stay
            hit = next((_describe(fruit, o, kind, owner, plant) for n, o, kind, owner in near
                        if kind != "leaf" and trees.overlap(fruit, o)), None)
            if hit is not None:
                plant.fruits.remove(fruit)
                gone |= own
                _delete([fruit] + list(fruit.children))
                stats["fruits"] += 1
                stats["by"][hit] = stats["by"].get(hit, 0) + 1
                continue
            for n, o, kind, owner in near:
                if kind == "leaf" and trees.overlap(fruit, o):
                    owner.leaves.remove(o)
                    gone.add(n)
                    _delete([o])
                    stats["leaves"] += 1

    # leaves that the room or another plant's stem cuts through (a plant grown later
    # only steers its stems around solid things, not around earlier leaves)
    solid = [(o, owner) for n, (o, kind, owner) in parts.items() if kind in ("stem", "room") and n not in gone]
    stats["leaves_cut"] = 0
    for plant in plants:
        for leaf in list(plant.leaves):
            if any(owner is not plant and trees.overlap(leaf, o) for o, owner in solid):
                plant.leaves.remove(leaf)
                _delete([leaf])
                stats["leaves_cut"] += 1
    return stats
