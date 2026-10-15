""" Notes
- After changes to imported files, reset the blender PY terminal/prosess
- BPY issues, must run through "Blender: run script" to work

"""

# 1.Libs ---------------------------------------------------------#
import sys
import os
# Fixing script finding due to blender PY module issues
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.append(script_dir)
import bpy # pyright: ignore[reportMissingModuleSource]
from mathutils import Vector # pyright: ignore[reportMissingModuleSource]
import numpy as np
import random
import time 
from pepper import PepperParams, PepperGenerator, remove_collection
from camera import Camera, circle_points
from blendVSC_test import Shelf, createAreaLight, createCollection
from scene_reset import full_reset
from bbox import export_bboxes


#-----------------------------------------------------#
full_reset()
camera = Camera(name= "Camera")
stereoCam = camera.create_stereo_cam(baseline= 0.2)
camera.set_active()
PP = PepperParams()

pts = []

NR_OCCASIONS = 2

# Shelf with a pepper on every spot
shelf = Shelf(name= "Shelf", nrStories= 3, shelfSpace= 0.8, shelfScale= (1, 0.5, 0.05))
spots = shelf.createSpots(6)

def placePeppers(spots, seed= None):
    """Replace all peppers with a fresh random set, one on every spot."""
    remove_collection("Peppers")
    pepperCol = createCollection("Peppers")
    gen = PepperGenerator(seed= seed)
    for s, storySpots in enumerate(spots):
        for i, pos in enumerate(storySpots):
            pepper = gen.create_random(f"Pepper_{s}_{i}", collection= pepperCol)
            # Origin is the pepper's centre -> lift by its lowest point so it rests on the shelf
            bottom = min(v[2] for v in pepper.bound_box)
            pepper.location = (pos[0], pos[1], pos[2] - bottom)
    print(f"Placed {sum(len(s) for s in spots)} peppers, seed {gen.seed}")
    return gen.seed

# Camera circles the shelf one story at a time, bottom to top
bpy.context.view_layer.update()
storyTops = [story.matrix_world.translation + Vector((0, 0, story.scale[2] / 2))
             for story in shelf.stories]
camera.orbit_levels(
    targets= storyTops,
    radius= 1.2,
    height= 0.25,               # slightly above the peppers, looking down at them
    frames_per_lap= 10,
    transition_frames= 1,
)
print(f"Animation: frames {bpy.context.scene.frame_start}-{bpy.context.scene.frame_end}")

# Same shelf and camera path each occasion, new peppers each time
for n in range(NR_OCCASIONS):
    seed = placePeppers(spots)
    camera.render_SVframes(out_dir= f"//boxes_test{n}/")
    peppers = [o for o in bpy.data.collections["Peppers"].objects if o.parent is None]  # not the stems
    export_bboxes(camera, peppers, out_dir= f"//boxes{n}/", class_names= ("pepper",))
    print(f"Rendered occasion {n} (pepper seed {seed})")

#light = createAreaLight(name= "ligh", pos= (0,0,1), power=300)
"""
for i in range(5):
    gen = PepperGenerator(seed= random.random())
    pepper = gen.create_random("Pepper")
    pepper.scale = (5,5,5)
    pepper.location = (0,0,0)
    print("Pepper Generated")
    if len(pts)<1:
        pts = circle_points(pepper, n_pts= 20, radius=2)
        camera.animate_path(
        pts= pts,
        target= pepper,
        lim_rot= [-0.2, 0.2],
        lim_trans= [-0.1,0.1],
        t_axis=[1,1,1],
        r_axis=[1,1,1],
        start=1
    )
    camera.render_SVframes(out_dir= f"//render{i}/")
    print(f"renderd scene {i}")
    full_reset(keep_camera=True, keep_lights=True)
"""