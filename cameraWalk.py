"""
Random-walk camera renderer for Blender (bpy).

The camera does a smooth random walk on a sphere around a target object,
always looking at it. Each step is keyframed (so you can scrub the animation)
and optionally rendered to an image file. Camera poses are also saved to JSON.

Usage:
  - In Blender: open the Scripting tab, load this file, select your target
    object (or set TARGET_NAME), and press Run Script.
  - Headless:   blender my_scene.blend --background --python random_walk_render.py
"""

import bpy # pyright: ignore[reportMissingModuleSource]
import json
import math
import os
import random
from mathutils import Vector # pyright: ignore[reportMissingModuleSource]

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
TARGET_NAME = None          # Name of the object to orbit. None = active object.
CAMERA_NAME = "RandomWalkCam"

NUM_FRAMES = 60             # Number of frames / images
SEED = 42                   # Random seed (None for different walk every run)

# Distance from the object. None = auto (based on object size).
START_RADIUS = None
RADIUS_MIN_FACTOR = 0.7     # Radius stays within [start*min, start*max]
RADIUS_MAX_FACTOR = 1.5

# Elevation limits in degrees (0 = horizon, 90 = straight above)
ELEVATION_MIN_DEG = -10.0
ELEVATION_MAX_DEG = 70.0
START_ELEVATION_DEG = 20.0

# Step sizes (standard deviation of the random kick per frame)
AZIMUTH_STEP_DEG = 8.0
ELEVATION_STEP_DEG = 4.0
RADIUS_STEP_FACTOR = 0.04   # fraction of start radius

# Momentum 0..1: 0 = jittery pure random walk, ~0.8 = smooth drifting motion
MOMENTUM = 0.75

# Rendering
RENDER = True               # False = only keyframe the camera, no rendering
OUTPUT_DIR = "//random_walk_renders/"   # "//" = next to the .blend file
FILE_PREFIX = "frame_"
FILE_FORMAT = "PNG"         # PNG, JPEG, OPEN_EXR, ...
RESOLUTION = (1280, 720)    # None = keep scene setting
SAVE_POSES_JSON = True


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def get_target():
    if TARGET_NAME:
        obj = bpy.data.objects.get(TARGET_NAME)
        if obj is None:
            raise ValueError(f"No object named '{TARGET_NAME}' in the scene.")
        return obj
    obj = bpy.context.view_layer.objects.active
    if obj is None:
        raise ValueError("No active object. Select a target or set TARGET_NAME.")
    return obj


def world_bbox(obj):
    """Return (center, size) of the object's world-space bounding box."""
    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    lo = Vector((min(c.x for c in corners), min(c.y for c in corners), min(c.z for c in corners)))
    hi = Vector((max(c.x for c in corners), max(c.y for c in corners), max(c.z for c in corners)))
    return (lo + hi) / 2.0, max((hi - lo).length, 1e-3)


def get_or_create_camera(scene):
    cam = bpy.data.objects.get(CAMERA_NAME)
    if cam is None or cam.type != 'CAMERA':
        cam_data = bpy.data.cameras.new(CAMERA_NAME)
        cam = bpy.data.objects.new(CAMERA_NAME, cam_data)
        scene.collection.objects.link(cam)
    scene.camera = cam
    return cam


def spherical_to_cartesian(center, radius, azimuth, elevation):
    return center + Vector((
        radius * math.cos(elevation) * math.cos(azimuth),
        radius * math.cos(elevation) * math.sin(azimuth),
        radius * math.sin(elevation),
    ))


def look_at(cam, target_point):
    direction = target_point - cam.location
    cam.rotation_mode = 'XYZ'
    cam.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()


def bounce(value, velocity, lo, hi):
    """Keep value inside [lo, hi] by reflecting off the limits."""
    if value < lo:
        value, velocity = lo + (lo - value), abs(velocity)
    elif value > hi:
        value, velocity = hi - (value - hi), -abs(velocity)
    return min(max(value, lo), hi), velocity


def resolve_output_dir():
    path = OUTPUT_DIR
    if path.startswith("//") and not bpy.data.filepath:
        # Unsaved .blend: "//" has no meaning, fall back to home folder
        path = os.path.join(os.path.expanduser("~"), "random_walk_renders")
    path = bpy.path.abspath(path)
    os.makedirs(path, exist_ok=True)
    return path


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    if SEED is not None:
        random.seed(SEED)

    scene = bpy.context.scene
    target = get_target()
    center, size = world_bbox(target)
    cam = get_or_create_camera(scene)

    radius0 = START_RADIUS if START_RADIUS else size * 1.8
    r_min, r_max = radius0 * RADIUS_MIN_FACTOR, radius0 * RADIUS_MAX_FACTOR
    el_min, el_max = math.radians(ELEVATION_MIN_DEG), math.radians(ELEVATION_MAX_DEG)

    # Walk state
    az = random.uniform(0, 2 * math.pi)
    el = math.radians(START_ELEVATION_DEG)
    r = radius0
    v_az = v_el = v_r = 0.0

    sd_az = math.radians(AZIMUTH_STEP_DEG)
    sd_el = math.radians(ELEVATION_STEP_DEG)
    sd_r = radius0 * RADIUS_STEP_FACTOR

    # Scene / render setup
    scene.frame_start = 1
    scene.frame_end = NUM_FRAMES
    if RESOLUTION:
        scene.render.resolution_x, scene.render.resolution_y = RESOLUTION
        scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = FILE_FORMAT

    out_dir = resolve_output_dir() if (RENDER or SAVE_POSES_JSON) else None
    cam.animation_data_clear()
    poses = []

    for i in range(NUM_FRAMES):
        frame = i + 1

        if i > 0:
            # Random kick blended with previous velocity (momentum)
            v_az = MOMENTUM * v_az + (1 - MOMENTUM) * random.gauss(0, sd_az) * 2
            v_el = MOMENTUM * v_el + (1 - MOMENTUM) * random.gauss(0, sd_el) * 2
            v_r = MOMENTUM * v_r + (1 - MOMENTUM) * random.gauss(0, sd_r) * 2
            az += v_az
            el, v_el = bounce(el + v_el, v_el, el_min, el_max)
            r, v_r = bounce(r + v_r, v_r, r_min, r_max)

        scene.frame_set(frame)
        cam.location = spherical_to_cartesian(center, r, az, el)
        look_at(cam, center)
        cam.keyframe_insert(data_path="location", frame=frame)
        cam.keyframe_insert(data_path="rotation_euler", frame=frame)

        poses.append({
            "frame": frame,
            "location": list(cam.location),
            "rotation_euler": list(cam.rotation_euler),
            "matrix_world": [list(row) for row in cam.matrix_world],
            "azimuth_deg": math.degrees(az) % 360,
            "elevation_deg": math.degrees(el),
            "radius": r,
        })

    if RENDER:
        # every keyframed pose in one animation render: Blender keeps the scene loaded
        # between frames instead of setting it up again for every still
        original_filepath = scene.render.filepath
        scene.render.filepath = os.path.join(out_dir, f"{FILE_PREFIX}####")   # frame_0001.png, ...
        try:
            bpy.ops.render.render(animation=True)
        finally:
            scene.render.filepath = original_filepath

    if SAVE_POSES_JSON and out_dir:
        with open(os.path.join(out_dir, "camera_poses.json"), "w") as f:
            json.dump({"target": target.name, "center": list(center), "poses": poses}, f, indent=2)

    print(f"[random walk] done. Output: {out_dir}")


if __name__ == "__main__":
    main()