""" Notes 
Creating and manipulating cameras in blender
"""
import sys
import os
# Fixing script finding due to blender PY module issues
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.append(script_dir)
import bpy # pyright: ignore[reportMissingModuleSource]
from scene_reset import full_reset
import numpy as np
from mathutils import Vector, Matrix # pyright: ignore[reportMissingModuleSource]

class Camera:
    def __init__(self, name: str = "cam", collection=None):
        self.cam_data = bpy.data.cameras.new(name=name)
        self.obj = bpy.data.objects.new(name, self.cam_data)
        (collection or bpy.context.scene.collection).objects.link(self.obj)

    @property
    def name(self):
        return self.obj.name                      # real name, may be "cam.001"

    # --- rotation (radians by default: np.deg2rad / np.rad2deg to convert) ---
    def set_rotation(self, rot, is_rad=True):
        self.obj.rotation_euler = rot if is_rad else np.deg2rad(rot)

    def relative_rotation(self, rot=(0, 0, 0), is_rad=True):
        if not is_rad:
            rot = np.deg2rad(rot)
        self.obj.rotation_euler = Vector(self.obj.rotation_euler) + Vector(rot)

    # --- location ---
    def set_location(self, pos=(0, 0, 0)):
        self.obj.location = pos

    def relative_move(self, trans=(0, 0, 0)):
        self.obj.location += Vector(trans)

    def move_relative_to_obj(self, obj, offset=(0, -1, 0.5), look=True):
        """Place the camera at obj's position + offset, and optionally aim at obj."""
        self.obj.location = obj.matrix_world.translation + Vector(offset)
        if look:
            self.look_at(obj.matrix_world.translation)

    def look_at(self, target = (0, 0, 0)):
        direction = Vector(target) - self.obj.location
        self.obj.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()

    def set_active(self):
        bpy.context.scene.camera = self.obj
        return self

    # --- animation ---
    def animate_move(self, trans=(0.3, 0, 0), start=1, end=200, linear=True):
        """Move the camera by `trans` metres in total, from frame start to frame end."""
        scene = bpy.context.scene
        scene.frame_start, scene.frame_end = start, end

        self.obj.keyframe_insert(data_path="location", frame=start)
        self.relative_move(trans)
        self.obj.keyframe_insert(data_path="location", frame=end)

        if linear:   # constant speed instead of ease-in/ease-out
            for fc in self.obj.animation_data.action.fcurves:
                for kp in fc.keyframe_points:
                    kp.interpolation = 'LINEAR'
         
        
         


