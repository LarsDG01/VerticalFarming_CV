""" Notes
- After changes to imported files, reset the blender PY terminal/prosess
- BPY issues, must run through "Blender: run script" to work

Renders random images of pepper plants in 2 different scenes:
    0. grow room:     a random 6 x 6 m vertical farm room (greenhouse.py), one
                      shelf section filled with plants in the slab's holes
    1. greenhouse:    3 plants in pots on a soil floor, sun + sky
Every scene gets fresh random plants and a mix of close-ups (one fruit or
leaf), medium shots (one plant) and wide shots (all plants).

Output per scene: renders/dataset/scene_<i>/left/0001.png (+ right/ if STEREO)
with YOLO labels next to the images (classes: fruit, leaf), see bbox.py.
"""

# 1.Libs ---------------------------------------------------------#
import sys
import os
# Fixing script finding due to blender PY module issues
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.append(script_dir)
import bpy # pyright: ignore[reportMissingModuleSource]
from mathutils import Matrix, Quaternion, Vector # pyright: ignore[reportMissingModuleSource]
import math
import random
import numpy as np
import time
from camera import Camera
from blendVSC_test import Shelf, createCollection, applyColorMaterial
from scene_reset import full_reset
from bbox import export_bboxes, draw_yolo_folder
from plant import PlantGenerator, PLANT_TYPES, PART_NAMES, label_fn
from collision import Obstacles, resolve_fruit_overlaps, VoxelGrid
from greenhouse import GrowRoomGenerator, rack_layout, rack_levels


# 2.Settings -----------------------------------------------------#
SEED = None                 # None = new random images every run
OUT_DIR = os.path.join(script_dir, "renders", "dataset")
NR_PLANTS = 3               # vertical farm and greenhouse; the grow room fills a whole section
FILL_SHELVES = False        # grow room: every other section of all racks and stories gets linked
                            # copies of the camera's section's plants, shuffled over the holes and
                            # turned (shared meshes, ~no extra memory)
MAX_PLANT_HEIGHT = 0.8      # m, incl. leaves (fits under the LEDs of a grow room story)
LEAF_RESOLUTION = 0.6       # leaf mesh rows and columns, factor (old setting: 1.0, ~4x the faces)
LEAF_MATERIALS = (8, 4)     # shared leaf materials: (age bins, variants per bin); None = one per leaf (slow)
# shots per scene: a new random setup every 500 images (mid range only)
SHOTS = {"close": 0, "mid": 500, "far": 0}
RESOLUTION = (1280, 720)
RENDER_SAMPLES = 16         # EEVEE samples per image (64: ~1.6x slower, barely less noise)
SHADOW_RAYS = 3             # EEVEE soft-shadow rays per sample: 1 (default) speckles shelves and leaves
SHADOW_STEPS = 12           # steps per shadow ray (default 6)
STEREO = False             # True also renders a right image per shot
EXPORT_LABELS = True
RENDER = True               # False: only build the scene in Blender (no images or labels)
SCENE_IDS = [0]             # scenes to build, index into SCENES (each starts with a reset,
                            # so without rendering only the last one stays in Blender)
RUN_FOREVER = True          # keep cycling through SCENE_IDS, each round a new random setup,
                            # until stopped. Clean stop: create the file STOP_FILE, the run ends
                            # after the current scene (Ctrl+C / killing Blender loses the labels
                            # of the scene being rendered)
STOP_FILE = os.path.join(OUT_DIR, "STOP")
# label cutoffs: share of the object that must be visible, per class (0 fruit, 1 leaf),
# and the smallest box side in pixels
LABEL_FILTERS = dict(min_visibility={0: 0.25, 1: 0.5}, min_size=8)
FAST_LABELS = True          # vectorised box projection; False = the old per-vertex version
                            # (used when LABEL_METHOD is None)
LABEL_METHOD = "mask"       # "mask": flat id render per image, fastest; "fast": ray casts; "old"
BOX_MODE = "visible"        # mask only: "visible" = box around the visible part, "full" = whole object
DRAW_BOXES = False         # also save the images with their label boxes drawn on (left_bbox/)
CHECK_OVERLAPS = True       # plants grow around the room and each other (stems steer and stop,
                            # leaves / peppers retry), then a final pass removes what still overlaps

seed = SEED if SEED is not None else random.randrange(2 ** 31)
rng = random.Random(seed)
print(f"Seed {seed} (set SEED to this to rebuild the same scenes)")


# 3.Helpers ------------------------------------------------------#
def noiseMaterial(name, colorA, colorB, scale=20.0, roughness=0.8):
    """Two colours mixed by a noise texture, for floors that don't look flat."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = scale
    noise.inputs["Detail"].default_value = 8.0
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = colorA
    ramp.color_ramp.elements[1].color = colorB
    links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = roughness
    return mat

def createFloor(name, size, z, material):
    bpy.ops.mesh.primitive_plane_add(size=size, location=(0, 0, z))
    floor = bpy.context.active_object
    floor.name = name
    floor.data.materials.append(material)
    return floor

def createPot(name, pos, collection, radius=0.08, height=0.12):
    """Pot standing on pos; returns it and the soil surface where the plant goes."""
    bpy.ops.mesh.primitive_cylinder_add(radius=radius, depth=height, vertices=32,
                                        location=(pos[0], pos[1], pos[2] + height / 2))
    pot = bpy.context.active_object
    pot.name = name
    for coll in list(pot.users_collection):
        coll.objects.unlink(pot)
    collection.objects.link(pot)
    applyColorMaterial(pot, f"{name}_mat", color=(0.03, 0.03, 0.03, 1), roughness=0.6)
    return pot, Vector((pos[0], pos[1], pos[2] + height))

def setWorld(color, strength):
    scene = bpy.context.scene
    world = scene.world or bpy.data.worlds.new("World")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (*color, 1.0)
    bg.inputs["Strength"].default_value = strength

def worldBox(objs):
    """World-space (min, max) corners around all objs."""
    pts = [o.matrix_world @ Vector(c) for o in objs for c in o.bound_box]
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return lo, hi

def renderSettings():
    scene = bpy.context.scene
    engines = bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items.keys()
    scene.render.engine = next(e for e in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE", "CYCLES") if e in engines)
    scene.render.resolution_x, scene.render.resolution_y = RESOLUTION
    scene.render.resolution_percentage = 100
    scene.eevee.taa_render_samples = RENDER_SAMPLES
    if hasattr(scene.eevee, "shadow_ray_count"):       # EEVEE 4.2+
        scene.eevee.shadow_ray_count = SHADOW_RAYS
        scene.eevee.shadow_step_count = SHADOW_STEPS
    bpy.context.scene.render.use_persistent_data = True
    if hasattr(scene.eevee, "use_gtao"):
        scene.eevee.use_gtao = True     # ambient occlusion, darkens the inside of the foliage

 
# 4.Scenes -------------------------------------------------------#
# Each builder returns the spots (soil surfaces) the plants stand on, the
# azimuth range [deg] the camera may look from (-90 = from the front, -Y), the
# box (min, max corner) the camera must stay in, or None for anywhere, and a
# fill(plants, collection) step run after the plants are placed (or None), which
# returns more objects to label.

def buildGrowRoom(collection):
    """Grow room with one random section of one story filled with plants, the one the
    camera works in. With FILL_SHELVES every other section gets copies of it."""
    room = GrowRoomGenerator(seed=rng.randrange(2 ** 31)).create_random("GrowRoom", collection)
    p = room.params
    r, tier, sec = rng.randrange(2), rng.randrange(p.tiers), rng.randrange(p.sections)

    def holes(r, tier, sec):
        _, cy, ly = rack_layout(p)[r]
        y0 = cy - ly / 2 + sec * ly / p.sections
        return [s for s in room.spots[r][tier] if y0 <= s.y < y0 + ly / p.sections]

    hero = holes(r, tier, sec)
    spots = room.add_net_pots(hero)
    others = [(rr, holes(rr, tt, ss)) for rr in range(len(room.spots)) for tt in range(p.tiers)
              for ss in range(p.sections) if FILL_SHELVES and (rr, tt, ss) != (r, tier, sec)]
    if others:
        room.add_net_pots([s for _, h in others for s in h], "NetPots_copies")
    print(f"  Grow room: rack {r}, story {tier}, section {sec}, {len(spots)} plants"
          + (f", copies in {len(others)} more sections" if others else ""))

    def fill(plants, plantCol, tries=8):
        """The other sections get the same plants, shuffled over the holes and each turned
        at random. Every section has the same hole grid, so only the neighbours and the
        rack (uprights, fans) can get in the way: each copy tries a few turns, keeps the one
        with the fewest collisions in a voxel grid of everything placed so far, and leaves
        out the leaves and peppers that still collide (the whole plant if a stem would hit
        the rack)."""
        bpy.context.view_layer.update()
        grids = {}
        for rr, (cx, cy, ly) in enumerate(rack_layout(p)):
            d = p.rack_depth / 2 + 0.6          # leaves reach out over the slab edge
            grids[rr] = VoxelGrid((cx - d, cy - ly / 2 - 0.6, 0.0), (cx + d, cy + ly / 2 + 0.6, p.rack_height))
            for lo, hi in room.blocks:
                grids[rr].add_box(lo, hi)
        shapes = [plantPoints(pl, base) for pl, base in zip(plants, hero)]
        for owner, ((_, pts, _, _), base) in enumerate(zip(shapes, hero), start=1):
            grids[r].add(pts + np.array(base), owner)

        owner = len(plants)
        index = 1 + max(o.pass_index for pl in plants
                        for o in pl.objects() + [c for f in pl.fruits for c in f.children])
        parts, dropped, skipped = [], 0, 0
        for k, (rr, section) in enumerate(others, start=1):
            order = rng.sample(range(len(plants)), len(plants))
            for j, hole in enumerate(section):
                i = order[j % len(order)]
                objs, pts, starts, kind = shapes[i]
                best = None
                for _ in range(tries):
                    a = rng.uniform(0, 2 * math.pi)
                    c, s_ = math.cos(a), math.sin(a)
                    world = pts @ np.array(((c, s_, 0.0), (-s_, c, 0.0), (0.0, 0.0, 1.0))) + np.array(hole)
                    own = grids[rr].owners(world)
                    hit = np.logical_or.reduceat(own != 0, starts)
                    rack = np.logical_or.reduceat(own == VoxelGrid.ROOM, starts)
                    score = (1000 * (rack & (kind == 0)).sum() + 10 * (hit & (kind == 0)).sum()
                             + 3 * (hit & (kind == 1)).sum() + (hit & (kind == 2)).sum())
                    if best is None or score < best[0]:
                        best = (score, a, world, hit, rack)
                    if score == 0:
                        break
                _, a, world, hit, rack = best
                if (rack & (kind == 0)).any():
                    skipped += 1
                    continue
                drop = hit & (kind > 0)
                gone = {objs[n].name for n in np.flatnonzero(drop)}
                drop |= np.array([o.parent is not None and o.parent.name in gone for o in objs])  # pepper stems
                owner += 1
                grids[rr].add(world[np.repeat(~drop, np.diff(np.append(starts, len(world))))], owner)
                T = Matrix.Translation(hole) @ Matrix.Rotation(a, 4, 'Z') @ Matrix.Translation(-hero[i])
                new, index = copyPlant(plants[i], T, plantCol, f"S{k}_{j}",
                                       {objs[n].name for n in np.flatnonzero(drop)}, index)
                parts += new
                dropped += int((drop & (kind > 0)).sum())
        print(f"  Copies: {owner - len(plants)} plants, {dropped} colliding leaves / peppers left out, "
              f"{skipped} holes left empty (stem would hit the rack)")
        return parts

    # camera in the aisle, between this story's slab and the LEDs above it
    levels = rack_levels(p)
    aisle = p.width / 2 - p.wall_gap - p.rack_depth - 0.15
    camBox = (Vector((-aisle, -p.length / 2 + 0.3, levels[tier] + 0.15)),
              Vector((aisle, p.length / 2 - 0.3, levels[tier + 1] - 0.15)))
    cx = rack_layout(p)[r][0]
    return spots, ((-50, 50) if cx < 0 else (130, 230)), camBox, (fill if others else None)

def buildVerticalFarm(collection):
    shelf = Shelf(name="Shelf", shelfSpace=1.1, nrStories=2, shelfScale=(1.9, 0.6, 0.04),
                  lightPower=rng.uniform(250, 450), shelfColor=(0.85, 0.85, 0.85, 1),
                  poleColor=(0.5, 0.5, 0.52, 1), poleRadius=0.02)
    # LED panels: mostly white, sometimes the pink of red/blue grow lights
    ledColor = rng.choice([(1.0, 1.0, 1.0), (1.0, 0.95, 0.88), (1.0, 0.75, 0.9)])
    for light in shelf.lights:
        light.data.color = ledColor
    createFloor("Floor", 12, 0.0, noiseMaterial("Floor_mat", (0.25, 0.25, 0.25, 1), (0.35, 0.34, 0.33, 1)))
    setWorld((0.6, 0.6, 0.65), rng.uniform(0.1, 0.3))

    spots = shelf.createSpots(NR_PLANTS)[0]          # bottom story
    return [createPot(f"Pot_{i}", s, collection)[1] for i, s in enumerate(spots)], (-140, -40), None, None

def buildGreenhouse(collection):
    createFloor("Ground", 30, 0.0, noiseMaterial("Ground_mat", (0.08, 0.05, 0.03, 1), (0.2, 0.14, 0.09, 1), scale=40))
    sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
    sun.data.energy = rng.uniform(2.5, 4.5)
    sun.data.angle = math.radians(rng.uniform(1, 10))     # softer shadows through the greenhouse roof
    sun.rotation_euler = (math.radians(rng.uniform(20, 55)), 0, rng.uniform(0, 2 * math.pi))
    collection.objects.link(sun)
    setWorld((0.55, 0.7, 0.95), rng.uniform(0.6, 1.0))

    gap = 0.6
    spots = [((i - (NR_PLANTS - 1) / 2) * gap + rng.uniform(-0.05, 0.05), rng.uniform(-0.08, 0.08), 0.0)
             for i in range(NR_PLANTS)]
    return [createPot(f"Pot_{i}", s, collection)[1] for i, s in enumerate(spots)], (-180, 180), None, None

SCENES = [buildGrowRoom, buildGreenhouse]


# 5.Plants -------------------------------------------------------#
def placePlants(spots, collection, passIndex=1, room=()):
    """A random plant (random preset) on every spot. With CHECK_OVERLAPS each plant
    grows around the room meshes and the plants placed before it."""
    obstacles = Obstacles(room) if CHECK_OVERLAPS else None
    plants = []
    for i, spot in enumerate(spots):
        preset = rng.choice(list(PLANT_TYPES))
        gen = PlantGenerator(preset, seed=rng.randrange(2 ** 31), pass_index_start=passIndex)
        # the final place is known before growing, so the plant can avoid its surroundings
        placement = Matrix.Translation(spot) @ Matrix.Rotation(rng.uniform(0, 2 * math.pi), 4, 'Z')
        plant = gen.create_random(f"Plant_{i}", collection, placement=placement, obstacles=obstacles,
                                  max_height=MAX_PLANT_HEIGHT, leaf_resolution=LEAF_RESOLUTION,
                                  leaf_materials=LEAF_MATERIALS)
        if obstacles is not None:
            obstacles.add_plant(plant)
        passIndex = gen.next_index
        plants.append(plant)
        print(f"  Plant_{i}: {preset}, {len(plant.leaves)} leaves, {len(plant.fruits)} fruits, seed {gen.seed}")
    bpy.context.view_layer.update()
    return plants

def placeRandomPlants(room, n, collection, holes=None, passIndex=1):
    """n random plants in n different random plant holes of a grow room (default: any
    hole of any rack and story), each in a net pot, grown around the room and each
    other like placePlants. Every plant is unique, so memory grows with n (~0.3 GB per
    plant at LEAF_RESOLUTION 0.6). Returns the plants."""
    holes = room.all_spots() if holes is None else holes
    if n > len(holes):
        raise ValueError(f"{n} plants, but the room has only {len(holes)} plant holes")
    spots = room.add_net_pots(rng.sample(holes, n), "NetPots_random")
    bpy.context.view_layer.update()
    return placePlants(spots, collection, passIndex, room=[o for o in room.objects if o.type == 'MESH'])

def plantPoints(plant, base):
    """All of a plant's objects with their vertices relative to base (world space minus
    base), for VoxelGrid tests: (objects, points (N, 3), index of each object's first
    point, kind per object: 0 stem / pepper stem, 1 pepper, 2 leaf)."""
    stems = [s.obj for s in plant.stems]
    calyx = [c for f in plant.fruits for c in f.children]
    objs = stems + plant.fruits + plant.leaves + calyx
    kind = np.array([0] * len(stems) + [1] * len(plant.fruits) + [2] * len(plant.leaves) + [0] * len(calyx))
    pts, starts, n = [], [], 0
    for o in objs:
        co = np.empty(len(o.data.vertices) * 3)
        o.data.vertices.foreach_get("co", co)
        M = np.array(o.matrix_world)
        pts.append(co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3] - np.array(base))
        starts.append(n)
        n += len(pts[-1])
    return objs, np.vstack(pts), np.array(starts), kind

def copyPlant(plant, T, collection, prefix, drop=(), passIndex=1):
    """Linked copy of a plant (every object shares its mesh with the original, so it
    costs almost no memory but still gets its own labels), moved by the world transform
    T, without the objects named in drop. Returns (copied leaves and peppers, next pass index)."""
    objs = ([s.obj for s in plant.stems] + plant.leaves + plant.fruits
            + [c for f in plant.fruits for c in f.children])
    copies = {}
    for o in objs:
        if o.name not in drop:
            c = copies[o.name] = o.copy()
            c.name = f"{prefix}_{o.name}"
            collection.objects.link(c)
    for o in objs:                      # copies keep their local transforms and parent inverse
        c = copies.get(o.name)
        if c is None:
            continue
        if o.parent is None:
            c.matrix_basis = T @ o.matrix_world
        else:
            c.parent = copies[o.parent.name]
        c.pass_index = passIndex
        passIndex += 1
    return [copies[o.name] for o in plant.leaves + plant.fruits if o.name in copies], passIndex


# 6.Camera shots -------------------------------------------------#
def shotPose(kind, plants, azRange, camBox=None):
    """Camera (position, target) for one shot, the position kept inside camBox.
    close: one fruit or upper leaf, from outside the plant
    mid:   one whole plant
    far:   all plants"""
    if kind == "far":
        lo, hi = worldBox([o for p in plants for o in p.objects()])
        target = (lo + hi) / 2
        dist = rng.uniform(1.6, 2.4)
        az = math.radians(rng.uniform(*azRange))
        el = math.radians(rng.uniform(-5, 12))
    else:
        plant = rng.choice(plants)
        base = plant.obj.matrix_world.translation
        lo, hi = worldBox(plant.objects())
        if kind == "mid":
            target = Vector((base.x, base.y, lo.z + rng.uniform(0.35, 0.55) * (hi.z - lo.z)))
            dist = rng.uniform(0.75, 1.1)
            az = math.radians(rng.uniform(*azRange))
            el = math.radians(rng.uniform(-10, 10))
        else:
            upper = [l for l in plant.leaves if worldBox([l])[0].z > lo.z + 0.5 * (hi.z - lo.z)]
            pick = (rng.choice(plant.fruits) if plant.fruits and rng.random() < 0.6
                    else rng.choice(upper or plant.leaves))
            a, b = worldBox([pick])
            target = (a + b) / 2
            # look from the side the part grows towards, so the camera stays outside the plant
            out = target - base
            az = math.atan2(out.y, out.x) if out.xy.length > 1e-3 else math.radians(rng.uniform(*azRange))
            az += math.radians(rng.uniform(-35, 35))
            dist = rng.uniform(0.25, 0.4)
            el = math.radians(rng.uniform(-20, 15))
    pos = target + dist * Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
    if camBox is not None:
        boxLo, boxHi = camBox
        pos = Vector([min(max(c, a), b) for c, a, b in zip(pos, boxLo, boxHi)])
    return pos, target

def keyShots(camera, plants, azRange, camBox=None):
    """One keyframed camera pose per frame, shot kinds in random order."""
    kinds = [k for k, n in SHOTS.items() for _ in range(n)]
    rng.shuffle(kinds)
    for frame, kind in enumerate(kinds, start=1):
        pos, target = shotPose(kind, plants, azRange, camBox)
        camera.set_location(pos)
        # aim at the target with a bit of roll about the viewing axis
        roll = Quaternion((0, 0, 1), rng.uniform(-0.08, 0.08))
        camera.obj.rotation_euler = ((target - pos).to_track_quat('-Z', 'Y') @ roll).to_euler('XYZ')
        camera.set_SVframes(frame)
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 1, len(kinds)
    return kinds


# 7.Main ---------------------------------------------------------#
def newOutDir():
    """Creates and returns a new, empty scene_<k> folder after the existing ones in
    OUT_DIR. Existing folders are never reused, so earlier renders are never overwritten
    (also not by a second Blender rendering at the same time)."""
    os.makedirs(OUT_DIR, exist_ok=True)
    used = [int(d[6:]) for d in os.listdir(OUT_DIR) if d.startswith("scene_") and d[6:].isdigit()]
    k = max(used, default=-1) + 1
    while True:
        outDir = os.path.join(OUT_DIR, f"scene_{k}")
        try:
            os.makedirs(outDir)         # fails if it exists: another run took it first
            return outDir
        except FileExistsError:
            k += 1

def sceneQueue():
    """Scene ids: SCENE_IDS once, or round after round with RUN_FOREVER. Stops early
    when STOP_FILE exists (it is removed again)."""
    while True:
        for s in SCENE_IDS:
            if os.path.exists(STOP_FILE):
                os.remove(STOP_FILE)
                print("Stop file found, stopping")
                return
            yield s
        if not (RUN_FOREVER and RENDER):
            return

t0 = time.time()
if os.path.exists(STOP_FILE):           # left over from an earlier run
    os.remove(STOP_FILE)
images = 0
for s in sceneQueue():
    buildScene = SCENES[s]
    full_reset()
    renderSettings()
    print(f"Scene {s}: {buildScene.__name__}")
    plantCol = createCollection("Plants")
    spots, azRange, camBox, fill = buildScene(createCollection("Scene"))
    bpy.context.view_layer.update()
    room = [o for o in bpy.context.scene.objects if o.type == 'MESH']     # no plants yet
    plants = placePlants(spots, plantCol, room=room)
    if CHECK_OVERLAPS:
        t = time.time()
        stats = resolve_fruit_overlaps(plants, room)
        print(f"  Overlaps: removed {stats['fruits']} peppers {stats['by']}, "
              f"{stats['leaves']} leaves for peppers, {stats['leaves_cut']} leaves cut by stems/room "
              f"({time.time() - t:.1f} s)")
    copies = []                         # copied leaves and peppers, labelled too
    if fill is not None:
        t = time.time()
        copies = fill(plants, plantCol)
        print(f"  Copies: {len(copies)} leaves and peppers in the other sections ({time.time() - t:.1f} s)")

    camera = Camera(name="Camera").set_settings(lens=rng.choice([28, 35]), clip=(0.01, 100))
    if STEREO:
        camera.create_stereo_cam(baseline=0.06)
    camera.set_active()
    kinds = keyShots(camera, plants, azRange, camBox)
    if not RENDER:
        print(f"Scene {s} built, camera shots keyed on frames 1-{len(kinds)} (not rendered)")
        continue

    outDir = newOutDir()
    camera.render_SVframes(out_dir=outDir)
    if EXPORT_LABELS:
        parts = [o for p in plants for o in p.leaves + p.fruits] + copies
        export_bboxes(camera, parts, outDir, class_names=PART_NAMES, label_fn=label_fn,
                      fast=FAST_LABELS, method=LABEL_METHOD, box=BOX_MODE, **LABEL_FILTERS)
        if DRAW_BOXES:
            draw_yolo_folder(os.path.join(outDir, "left"))
    images += len(kinds) * (2 if STEREO else 1)
    print(f"Scene {s} rendered to {outDir} ({images} images this run, {time.time() - t0:.0f} s)")

print(f"Done in {time.time() - t0:.0f} s")
