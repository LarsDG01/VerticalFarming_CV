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
import time
from camera import Camera
from blendVSC_test import Shelf, createCollection, applyColorMaterial
from scene_reset import full_reset
from bbox import export_bboxes, draw_yolo_folder
from plant import PlantGenerator, PLANT_TYPES, PART_NAMES, label_fn
from collision import Obstacles, resolve_fruit_overlaps
from greenhouse import GrowRoomGenerator, rack_layout, rack_levels


# 2.Settings -----------------------------------------------------#
SEED = None                 # None = new random images every run
OUT_DIR = os.path.join(script_dir, "renders", "dataset")
NR_PLANTS = 3               # vertical farm and greenhouse; the grow room fills a whole section
MAX_PLANT_HEIGHT = 0.8      # m, incl. leaves (fits under the LEDs of a grow room story)
LEAF_RESOLUTION = 0.5       # leaf mesh rows and columns, factor (old setting: 1.0, ~4x the faces)
# shots per scene, 2 scenes -> 20 images
SHOTS = {"close": 3, "mid": 3, "far": 4}
RESOLUTION = (1280, 720)
RENDER_SAMPLES = 16         # EEVEE samples per image (old setting: 64, ~2.6x slower)
STEREO = False             # True also renders a right image per shot
EXPORT_LABELS = False
RENDER = False              # False: only build the scene in Blender (no images or labels)
SCENE_IDS = [0]             # scenes to build, index into SCENES (each starts with a reset,
                            # so without rendering only the last one stays in Blender)
# label cutoffs: share of the object that must be visible, per class (0 fruit, 1 leaf),
# and the smallest box side in pixels
LABEL_FILTERS = dict(min_visibility={0: 0.25, 1: 0.5}, min_size=8)
FAST_LABELS = True          # vectorised box projection; False = the old per-vertex version
                            # (used when LABEL_METHOD is None)
LABEL_METHOD = "mask"       # "mask": flat id render per image, fastest; "fast": ray casts; "old"
BOX_MODE = "visible"        # mask only: "visible" = box around the visible part, "full" = whole object
DRAW_BOXES = True          # also save the images with their label boxes drawn on (left_bbox/)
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
    bpy.context.scene.render.use_persistent_data = True
    if hasattr(scene.eevee, "use_gtao"):
        scene.eevee.use_gtao = True     # ambient occlusion, darkens the inside of the foliage

 
# 4.Scenes -------------------------------------------------------#
# Each builder returns the spots (soil surfaces) the plants stand on, the
# azimuth range [deg] the camera may look from (-90 = from the front, -Y) and
# the box (min, max corner) the camera must stay in, or None for anywhere.

def buildGrowRoom(collection):
    """Grow room with one random section of one story filled with plants."""
    room = GrowRoomGenerator(seed=rng.randrange(2 ** 31)).create_random("GrowRoom", collection)
    p = room.params
    r, tier, sec = rng.randrange(2), rng.randrange(p.tiers), rng.randrange(p.sections)
    cx, cy, ly = rack_layout(p)[r]
    y0 = cy - ly / 2 + sec * ly / p.sections
    holes = [s for s in room.spots[r][tier] if y0 <= s.y < y0 + ly / p.sections]
    spots = room.add_net_pots(holes)
    print(f"  Grow room: rack {r}, story {tier}, section {sec}, {len(spots)} plants")

    # camera in the aisle, between this story's slab and the LEDs above it
    levels = rack_levels(p)
    aisle = p.width / 2 - p.wall_gap - p.rack_depth - 0.15
    camBox = (Vector((-aisle, -p.length / 2 + 0.3, levels[tier] + 0.15)),
              Vector((aisle, p.length / 2 - 0.3, levels[tier + 1] - 0.15)))
    return spots, ((-50, 50) if cx < 0 else (130, 230)), camBox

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
    return [createPot(f"Pot_{i}", s, collection)[1] for i, s in enumerate(spots)], (-140, -40), None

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
    return [createPot(f"Pot_{i}", s, collection)[1] for i, s in enumerate(spots)], (-180, 180), None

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
                                  max_height=MAX_PLANT_HEIGHT, leaf_resolution=LEAF_RESOLUTION)
        if obstacles is not None:
            obstacles.add_plant(plant)
        passIndex = gen.next_index
        plants.append(plant)
        print(f"  Plant_{i}: {preset}, {len(plant.leaves)} leaves, {len(plant.fruits)} fruits, seed {gen.seed}")
    bpy.context.view_layer.update()
    return plants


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
t0 = time.time()
for s in SCENE_IDS:
    buildScene = SCENES[s]
    full_reset()
    renderSettings()
    print(f"Scene {s}: {buildScene.__name__}")
    plantCol = createCollection("Plants")
    spots, azRange, camBox = buildScene(createCollection("Scene"))
    bpy.context.view_layer.update()
    room = [o for o in bpy.context.scene.objects if o.type == 'MESH']     # no plants yet
    plants = placePlants(spots, plantCol, room=room)
    if CHECK_OVERLAPS:
        t = time.time()
        stats = resolve_fruit_overlaps(plants, room)
        print(f"  Overlaps: removed {stats['fruits']} peppers {stats['by']}, "
              f"{stats['leaves']} leaves for peppers, {stats['leaves_cut']} leaves cut by stems/room "
              f"({time.time() - t:.1f} s)")

    camera = Camera(name="Camera").set_settings(lens=rng.choice([28, 35]), clip=(0.01, 100))
    if STEREO:
        camera.create_stereo_cam(baseline=0.06)
    camera.set_active()
    kinds = keyShots(camera, plants, azRange, camBox)
    if not RENDER:
        print(f"Scene {s} built, camera shots keyed on frames 1-{len(kinds)} (not rendered)")
        continue

    outDir = os.path.join(OUT_DIR, f"scene_{s}")
    camera.render_SVframes(out_dir=outDir)
    if EXPORT_LABELS:
        parts = [o for p in plants for o in p.leaves + p.fruits]
        export_bboxes(camera, parts, outDir, class_names=PART_NAMES, label_fn=label_fn,
                      fast=FAST_LABELS, method=LABEL_METHOD, box=BOX_MODE, **LABEL_FILTERS)
        if DRAW_BOXES:
            draw_yolo_folder(os.path.join(outDir, "left"))
    for frame, kind in enumerate(kinds, start=1):
        print(f"  {frame:04d}: {kind}")
    print(f"Scene {s} rendered to {outDir}")

print(f"Done in {time.time() - t0:.0f} s")
