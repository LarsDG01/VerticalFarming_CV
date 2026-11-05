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
import random
from mathutils import Vector, Matrix, Euler# pyright: ignore[reportMissingModuleSource]

def circle_points(obj, radius=1.0, n_pts=12, height=0.0, start_angle=0.0,
                  relative_height=True, clockwise=False):
    c = obj.matrix_world.translation
    direction = -1 if clockwise else 1
    angles = np.deg2rad(start_angle) + direction * np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
    z = c.z + height if relative_height else height
    return np.column_stack([
        c.x + radius * np.cos(angles),
        c.y + radius * np.sin(angles),
        np.full(n_pts, z),
    ])

class Camera:
    def __init__(self, name: str = "cam", collection=None):
        self.cam_data = bpy.data.cameras.new(name=name)
        self.obj = bpy.data.objects.new(name, self.cam_data)
        (collection or bpy.context.scene.collection).objects.link(self.obj)

    @property
    def name(self):
        return self.obj.name   
    
    def set_active(self):
        bpy.context.scene.camera = self.obj
        return self                   
    
    # --- rotation (radians by default: np.deg2rad / np.rad2deg to convert) ---
    def set_rotation(self, rot, is_rad=True):
        rotation = rot if is_rad else np.deg2rad(rot)
        self.obj.rotation_euler = tuple(rotation)

    def relative_rotation(self, rot=(0, 0, 0), is_rad=True):
        delta = Vector(rot if is_rad else np.deg2rad(rot))
        current = Vector(self.obj.rotation_euler)
        self.obj.rotation_euler = tuple(current + delta)
        
    def look_at(self, target = (0, 0, 0)):
        """ Looks at given cords, use obj.location to look at object"""
        direction = Vector(target) - Vector(self.obj.location)
        # compatible with the current rotation, so keyframed angles don't jump +-180 deg
        self.obj.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler(
            'XYZ', self.obj.rotation_euler)
        
    def look_at_obj(self, obj):
        if isinstance(obj.location, Vector):
            loc = obj.location
            dir = Vector(obj.location) - Vector(self.obj.location)
            self.obj.rotation_euler = dir.to_track_quat('-Z', 'Y').to_euler(
                'XYZ', self.obj.rotation_euler)
        else:
            print("obj.location not Vector")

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
            
    # --- Random Moves ---
    def random_tilt(self, rad_lim= [-0.25, 0.25], axises= [0,1,0], seed= None):
        if seed != None:
            random.seed(seed)
        a, b = rad_lim
        random_list = np.array([random.uniform(a, b) for _ in range(3)])
        rng_tilt = random_list * np.array(axises)
        self.relative_rotation(rng_tilt)
    
    def random_move(self, trans_lim= [-0.1, 0.1], axises= [1,1,1], seed= None):
        if seed != None:
            random.seed(seed)
        a, b = trans_lim
        random_list = np.array([random.uniform(a, b) for _ in range(3)])
        rng_trans = random_list * np.array(axises)
        self.relative_move(rng_trans)
        
    # --- camera settings ---
        
    def set_settings(self, lens=None, fov=None, sensor=None, sensor_fit=None,
                    cam_type=None, ortho_scale=None, clip=None, shift=None):
        """
        lens        : focal length in mm (bigger = more zoomed in)
        fov         : field of view in degrees (alternative to lens, set one or the other)
        sensor      : (width, height) of the sensor in mm
        sensor_fit  : 'AUTO', 'HORIZONTAL' or 'VERTICAL', which sensor side the lens/fov refers to
        cam_type    : 'PERSP' (normal), 'ORTHO' (no perspective) or 'PANO'
        ortho_scale : width of the view in metres, only for 'ORTHO'
        clip        : (near, far) in metres; nothing outside this range is rendered
        shift       : (x, y) off-centre framing without rotating, as a fraction of the frame
        """
        d = self.cam_data
        if cam_type is not None:    d.type = cam_type
        if sensor is not None:      d.sensor_width, d.sensor_height = sensor
        if sensor_fit is not None:  d.sensor_fit = sensor_fit
        if lens is not None:        d.lens_unit = 'MILLIMETERS'; d.lens = lens
        if fov is not None:         d.lens_unit = 'FOV'; d.angle = np.deg2rad(fov)
        if ortho_scale is not None: d.ortho_scale = ortho_scale
        if clip is not None:        d.clip_start, d.clip_end = clip
        if shift is not None:       d.shift_x, d.shift_y = shift
        return self
    
    # --- Stereo Vision ---
    def create_stereo_cam(self, copy_lens= True, baseline= 0.06,
                          vertical= 0.0, forward= 0.0, rot= 0.0):
        """
        Create and mount `stereo_cam/second` rigidly on `main/self` like a stereo rig. 
        `second` then follows every move and keyframe of `main` automatically.

        self   : your Camera instances (anything with .obj and .cam_data)
        baseline     : distance to the right of `main`, in metres (negative = to the left)
        vertical     : offset upwards in the image direction, metres
        forward      : offset along the viewing direction, metres
        rot          : toe-in in degrees, rotates `second` inwards so both cameras converge
                    (0 = parallel, which is what most stereo/depth algorithms expect)
        copy_lens    : give `stereo_cam` the same camera settings
        """
        collection = self.obj.users_collection[0] if self.obj.users_collection else None
        second = Camera(name=f"{self.name}_stereo", collection=collection)

        if copy_lens:   # swap the fresh camera data for a copy of main's settings
            empty_data = second.cam_data
            second.cam_data = self.cam_data.copy()
            second.cam_data.name = second.obj.name
            second.obj.data = second.cam_data
            bpy.data.cameras.remove(empty_data)

        # parent with identity inverse so location/rotation are in main's local frame
        second.obj.parent = self.obj
        second.obj.matrix_parent_inverse = Matrix.Identity(4)

        # camera local axes: +X = right, +Y = up, -Z = viewing direction
        second.obj.location = (baseline, vertical, -forward)
        # positive rotation about local Y turns the view towards -X, so flip
        # the sign with the baseline to always converge towards main
        toe_in = np.deg2rad(rot) * (1 if baseline >= 0 else -1)
        second.obj.rotation_euler = (0.0, toe_in, 0.0)

        self.stereo_cam = second
        return second

    
    # --- animation / frame setting---
    def animate_path(self, pts, target=None, start=1, 
                    random= True, lim_trans= None, lim_rot= None,
                    t_axis= [0,1,0], r_axis= [0,1,0]):
        """ 
        Creates a path from pts and sets frames/animations
        random ads random trans and or rot, set limits [a,b] for rng        
        """
        scene = bpy.context.scene
        scene.frame_start, scene.frame_end = start, len(pts)
        i=0
        for pt in pts:
            self.set_location(pt)
            if target != None:
                self.look_at_obj(target)
            if random:
                self.random_move(lim_trans, t_axis)
                self.random_tilt(lim_rot, r_axis)
            self.set_SVframes(i)
            i+=1
    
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

    """
    Keyframe the camera spiralling around a target while always looking at it.

    target       : a bpy object or an (x, y, z) point
    turns        : number of full laps around the target
    radius       : (start, end) horizontal distance from the target, in metres
                    (equal values = helix, different = conical spiral)
    height       : (start, end) height above the target's origin, in metres
    start, end   : first and last frame
    start_angle  : where the spiral begins, in degrees (0 = +X side)
    clockwise    : direction seen from above
    interpolation: 'LINEAR' (smooth playback) or 'CONSTANT' (hard cuts, for stills)
    """
              
    def spiral_frames(self, target, turns=3, radius=(1.5, 1.0), height=(0.2, 1.5),
                    start=1, end=200, start_angle=0.0, clockwise=False,
                    interpolation='LINEAR'):

        center = (target.matrix_world.translation.copy()
                if hasattr(target, "matrix_world") else Vector(target))
        scene = bpy.context.scene
        scene.frame_start, scene.frame_end = start, end

        # remove any old camera animation so keys don't mix
        self.obj.animation_data_clear()

        n = end - start
        direction = -1 if clockwise else 1
        prev_rot = None
        for i, frame in enumerate(range(start, end + 1)):
            t = i / n if n else 0.0                         # 0 -> 1 over the animation
            angle = np.deg2rad(start_angle) + direction * 2 * np.pi * turns * t
            r = radius[0] + (radius[1] - radius[0]) * t
            z = height[0] + (height[1] - height[0]) * t

            self.obj.location = center + Vector((r * np.cos(angle), r * np.sin(angle), z))

            # aim at the target; passing the previous rotation keeps the euler angles
            # continuous, so they don't jump from +180 to -180 degrees mid-spiral
            quat = (center - self.obj.location).to_track_quat('-Z', 'Y')
            self.obj.rotation_euler = (quat.to_euler('XYZ', prev_rot) if prev_rot
                                    else quat.to_euler('XYZ'))
            prev_rot = self.obj.rotation_euler.copy()

            self.obj.keyframe_insert(data_path="location", frame=frame)
            self.obj.keyframe_insert(data_path="rotation_euler", frame=frame)

        for fc in self._fcurves():
            for kp in fc.keyframe_points:
                kp.interpolation = interpolation
        return self

    """
    Keyframe the camera doing one lap around each target in turn (e.g. the
    stories of a shelf), rising to the next target between laps while it
    keeps circling, so the motion never stops.

    targets          : list of (x, y, z) points or bpy objects, orbited in order
    radius           : horizontal distance from each target, in metres
    height           : camera height above each target, in metres
    frames_per_lap   : frames for one full circle around a target
    transition_frames: frames for moving up/down to the next target
    turns_per_lap    : laps around each target (fractions allowed)
    start            : first frame; scene.frame_end is set to the last one
    """
    def orbit_levels(self, targets, radius=1.2, height=0.2, frames_per_lap=120,
                     transition_frames=30, turns_per_lap=1.0, start=1,
                     start_angle=0.0, clockwise=False, interpolation='LINEAR'):

        centers = [t.matrix_world.translation.copy() if hasattr(t, "matrix_world")
                   else Vector(t) for t in targets]
        direction = -1 if clockwise else 1
        self.obj.animation_data_clear()

        # the angle advances at the same speed during laps and transitions
        step = direction * 2 * np.pi * turns_per_lap / frames_per_lap

        def keyframes():
            for i, c in enumerate(centers):
                for f in range(frames_per_lap):
                    yield c
                if i + 1 < len(centers):
                    for f in range(transition_frames):
                        t = (f + 1) / (transition_frames + 1)
                        t = t * t * (3 - 2 * t)         # ease in/out between levels
                        yield c.lerp(centers[i + 1], t)
            yield centers[-1]                           # close the last lap

        prev_rot = None
        frame = start
        for k, center in enumerate(keyframes()):
            angle = np.deg2rad(start_angle) + step * k
            self.obj.location = center + Vector((radius * np.cos(angle),
                                                 radius * np.sin(angle), height))
            quat = (center - self.obj.location).to_track_quat('-Z', 'Y')
            self.obj.rotation_euler = (quat.to_euler('XYZ', prev_rot) if prev_rot
                                       else quat.to_euler('XYZ'))
            prev_rot = self.obj.rotation_euler.copy()

            self.obj.keyframe_insert(data_path="location", frame=frame)
            self.obj.keyframe_insert(data_path="rotation_euler", frame=frame)
            frame += 1

        scene = bpy.context.scene
        scene.frame_start, scene.frame_end = start, frame - 1
        for fc in self._fcurves():
            for kp in fc.keyframe_points:
                kp.interpolation = interpolation
        return self

    def set_SVframes(self, frameNr):
        """Keyframe the current pose of both stereo cameras at `frameNr`.
        `stereo_cam` is keyed in its local (rig) frame, so the baseline stays fixed."""
        cams = [self]
        if getattr(self, "stereo_cam", None) is not None:
            cams.append(self.stereo_cam)
        for cam in cams:
            cam.set_active()
            cam.obj.keyframe_insert(data_path="location", frame=frameNr)
            cam.obj.keyframe_insert(data_path="rotation_euler", frame=frameNr)
        self.set_active()

    def render_SVframes(self, out_dir="//stereo_renders/", start=None, end=None):
        """Render every frame from both stereo cameras, as one animation render per
        camera (Blender keeps the scene loaded between frames, instead of setting it up
        again for every still). The scene can only have one active camera, so each
        camera gets its own pass. Saves <out_dir>/left/0001.png and <out_dir>/right/0001.png, ..."""
        scene = bpy.context.scene
        cams = {"left": self}
        if getattr(self, "stereo_cam", None) is not None:
            cams["right"] = self.stereo_cam

        original = scene.render.filepath, scene.frame_start, scene.frame_end
        if start is not None:
            scene.frame_start = start
        if end is not None:
            scene.frame_end = end
        try:
            for side, cam in cams.items():
                cam.set_active()
                scene.render.filepath = os.path.join(out_dir, side, "####")   # -> 0001.png, ...
                bpy.ops.render.render(animation=True)
        finally:
            scene.render.filepath, scene.frame_start, scene.frame_end = original
            self.set_active()
        return self

    def _fcurves(self):
        """The camera's animation curves. Works in Blender 4.x and 5.x
        (5.0 removed action.fcurves in favour of layered actions)."""
        anim = self.obj.animation_data
        if anim is None or anim.action is None:
            return []
        if hasattr(anim.action, "fcurves"):                 # Blender < 5.0
            return anim.action.fcurves
        from bpy_extras.anim_utils import action_get_channelbag_for_slot # pyright: ignore[reportMissingModuleSource]
        channelbag = action_get_channelbag_for_slot(anim.action, anim.action_slot)
        return channelbag.fcurves if channelbag else []
         
   


