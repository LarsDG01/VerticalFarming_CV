""" Notes
2D bounding boxes for CV training data.
Projects every vertex of an object into a camera to get a tight box, clips it to the
image and checks how much of the object is actually visible (ray casts, so peppers
hidden behind poles/boards/other peppers are flagged or dropped). Only the object's
own mesh is labelled: children such as the pepper's stem and calyx are left out of
its box and count as occluders.

Output per rendered image <side>/0001.png:
    <side>/0001.txt     YOLO labels: "class cx cy w h", normalised 0-1
and per render folder:
    boxes.json          pixel boxes, visibility, class names, pepper params
"""
import sys
import os
# Fixing script finding due to blender PY module issues
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.append(script_dir)
import bpy # pyright: ignore[reportMissingModuleSource]
import json
import numpy as np
from mathutils import Vector # pyright: ignore[reportMissingModuleSource]
from bpy_extras.object_utils import world_to_camera_view # pyright: ignore[reportMissingModuleSource]


def render_size(scene=None):
    """Rendered image size in pixels (respects the resolution percentage)."""
    scene = scene or bpy.context.scene
    pct = scene.render.resolution_percentage / 100
    return int(scene.render.resolution_x * pct), int(scene.render.resolution_y * pct)


def _world_verts(obj):
    """World-space vertex positions of obj (not its children), as an (N, 3) array."""
    if obj.type != 'MESH':
        return np.zeros((0, 3))
    co = np.empty(len(obj.data.vertices) * 3)
    obj.data.vertices.foreach_get("co", co)
    M = np.array(obj.matrix_world)
    return co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]


def visible_fraction(obj, cam_obj, verts, scene=None, max_samples=150, depsgraph=None):
    """Fraction of sampled in-frame vertices that the camera can see
    (ray from the camera hits obj itself first)."""
    scene = scene or bpy.context.scene
    depsgraph = depsgraph or bpy.context.evaluated_depsgraph_get()
    origin = cam_obj.matrix_world.translation

    step = max(1, len(verts) // max_samples)
    seen = 0
    for v in verts[::step]:
        target = Vector(v)
        direction = target - origin
        dist = direction.length
        hit, loc, _, _, hit_obj, _ = scene.ray_cast(depsgraph, origin, direction.normalized(),
                                                    distance=dist + 1e-3)
        # no hit counts as seen (ray grazed past the vertex)
        if not hit or hit_obj.name == obj.name or (loc - target).length < 1e-3:
            seen += 1
    n = len(verts[::step])
    return seen / n if n else 0.0


def bbox_2d(obj, cam_obj, scene=None, check_visibility=True):
    """Pixel box (x_min, y_min, x_max, y_max) of obj in cam_obj's image, top-left origin.

    Returns a dict with the box, how much of the box lies inside the image
    ("in_frame") and how much of the object is not occluded ("visibility"),
    or None if the object is completely outside the image or behind the camera.
    """
    scene = scene or bpy.context.scene
    W, H = render_size(scene)
    verts = _world_verts(obj)
    if len(verts) == 0:
        return None

    # normalised camera coords: x, y in 0-1 (bottom-left origin), z = depth
    ndc = np.array([tuple(world_to_camera_view(scene, cam_obj, Vector(v))) for v in verts])
    front = ndc[:, 2] > 0
    if not front.any():
        return None
    ndc, verts = ndc[front], verts[front]

    x0, x1 = ndc[:, 0].min(), ndc[:, 0].max()
    y0, y1 = 1 - ndc[:, 1].max(), 1 - ndc[:, 1].min()   # flip to top-left origin
    full_area = (x1 - x0) * (y1 - y0)
    cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, 1), min(y1, 1)
    if cx1 <= cx0 or cy1 <= cy0:
        return None

    inside = (ndc[:, 0] >= 0) & (ndc[:, 0] <= 1) & (ndc[:, 1] >= 0) & (ndc[:, 1] <= 1)
    if not inside.any():
        return None
    visibility = visible_fraction(obj, cam_obj, verts[inside], scene) if check_visibility else 1.0

    return {
        "bbox": [cx0 * W, cy0 * H, cx1 * W, cy1 * H],
        "in_frame": float((cx1 - cx0) * (cy1 - cy0) / full_area) if full_area > 0 else 0.0,
        "visibility": visibility,
    }


# ---------------------------------------------------------------------------
# Fast versions: the same boxes as bbox_2d, but all vertices are projected in one
# numpy step instead of one world_to_camera_view call each, and the world-space
# vertices are computed once per object for all frames (only the camera moves).
# ---------------------------------------------------------------------------

def project_points(verts, cam_obj, scene=None):
    """world_to_camera_view for an (N, 3) array at once: x, y in 0-1 (bottom-left
    origin) and depth z, as an (N, 3) array."""
    scene = scene or bpy.context.scene
    M = np.array(cam_obj.matrix_world.normalized().inverted())
    co = verts @ M[:3, :3].T + M[:3, 3]                 # camera space, looking down -Z
    z = -co[:, 2]
    f0, f1, f2 = (np.array(v) for v in cam_obj.data.view_frame(scene=scene)[:3])
    if cam_obj.data.type == 'ORTHO':
        k = np.ones_like(z)
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            k = -z / f0[2]                              # frame corners scaled to each point's depth
    with np.errstate(divide="ignore", invalid="ignore"):
        x = (co[:, 0] - f2[0] * k) / ((f1[0] - f2[0]) * k)
        y = (co[:, 1] - f1[1] * k) / ((f0[1] - f1[1]) * k)
    out = np.column_stack([x, y, z])
    out[z == 0] = (0.5, 0.5, 0.0)                       # like world_to_camera_view
    return out


def vertex_cache(objects):
    """{name: world vertices} for bbox_2d_fast, built once while the objects don't move."""
    return {obj.name: _world_verts(obj) for obj in objects}


def bbox_2d_fast(obj, cam_obj, scene=None, cached=None, check_visibility=True, depsgraph=None,
                 min_in_frame=0.0, min_size=0.0):
    """bbox_2d with vectorised projection; cached = vertex_cache(...)[obj.name].
    Boxes that fail min_in_frame or min_size return None before the (slow) visibility
    ray casts, as frame_boxes would drop them anyway."""
    scene = scene or bpy.context.scene
    W, H = render_size(scene)
    verts = cached if cached is not None else vertex_cache([obj])[obj.name]
    if len(verts) == 0:
        return None

    ndc = project_points(verts, cam_obj, scene)
    front = ndc[:, 2] > 0
    if not front.any():
        return None
    ndc, verts = ndc[front], verts[front]

    x0, x1 = ndc[:, 0].min(), ndc[:, 0].max()
    y0, y1 = 1 - ndc[:, 1].max(), 1 - ndc[:, 1].min()   # flip to top-left origin
    full_area = (x1 - x0) * (y1 - y0)
    cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, 1), min(y1, 1)
    if cx1 <= cx0 or cy1 <= cy0:
        return None
    in_frame = float((cx1 - cx0) * (cy1 - cy0) / full_area) if full_area > 0 else 0.0
    if in_frame < min_in_frame or (cx1 - cx0) * W < min_size or (cy1 - cy0) * H < min_size:
        return None

    inside = (ndc[:, 0] >= 0) & (ndc[:, 0] <= 1) & (ndc[:, 1] >= 0) & (ndc[:, 1] <= 1)
    if not inside.any():
        return None
    visibility = (visible_fraction(obj, cam_obj, verts[inside], scene, depsgraph=depsgraph)
                  if check_visibility else 1.0)

    return {
        "bbox": [float(cx0 * W), float(cy0 * H), float(cx1 * W), float(cy1 * H)],
        "in_frame": in_frame,
        "visibility": visibility,
    }


# ---------------------------------------------------------------------------
# Mask labels: one extra flat Workbench render per frame in which every labelled
# object has its own colour (saved as float EXR, so the colours come back exactly).
# Visibility is then a pixel lookup instead of ray casts: an in-frame vertex of the
# object counts as seen if its pixel (or a neighbour) shows the object, the same
# meaning as visible_fraction. The box can also be the extent of the visible pixels.
# ---------------------------------------------------------------------------

_ID_LEVELS = 32                 # per colour channel: ids 1 .. 32 ** 3 - 1, 0 = nothing labelled


def _id_color(i):
    return tuple(((i // _ID_LEVELS ** c) % _ID_LEVELS + 0.5) / _ID_LEVELS for c in range(3)) + (1.0,)


class IdPass:
    """Switches the scene to a flat object-colour Workbench render while in use:

        with IdPass(objects, filepath) as id_pass:
            ids = id_pass.render()          # (H, W) int, top row first
            for frame, ids in id_pass.render_frames(1, 10):     # one animation render
                ...

    objects[k] gets id k + 1; every other object (including children such as a
    pepper's stem and calyx) and the background are 0. Settings and object colours
    are restored on exit."""

    def __init__(self, objects, filepath, scene=None):
        self.scene = scene or bpy.context.scene
        self.filepath = bpy.path.abspath(filepath)
        self.ids = {obj.name: k for k, obj in enumerate(objects, start=1)}

    def __enter__(self):
        s = self.scene
        sh, img = s.display.shading, s.render.image_settings
        settings = [
            (s.render, "engine", 'BLENDER_WORKBENCH'), (s.render, "film_transparent", True),
            (s.render, "filepath", self.filepath), (s.display, "render_aa", 'OFF'),
            (sh, "light", 'FLAT'), (sh, "color_type", 'OBJECT'), (sh, "show_cavity", False),
            (sh, "show_shadows", False), (sh, "show_object_outline", False),
            (sh, "show_specular_highlight", False), (sh, "show_xray", False),
            (s.view_settings, "view_transform", 'Standard'), (s.view_settings, "look", 'None'),
            (s.view_settings, "exposure", 0.0), (s.view_settings, "gamma", 1.0),
            (img, "file_format", 'OPEN_EXR'), (img, "color_mode", 'RGBA'), (img, "color_depth", '32'),
        ]
        self.saved = [(owner, attr, getattr(owner, attr)) for owner, attr, _ in settings]
        for owner, attr, value in settings:
            setattr(owner, attr, value)
        self.colors = {o.name: tuple(o.color) for o in s.objects}
        for o in s.objects:
            o.color = _id_color(self.ids.get(o.name, 0))
        return self

    def __exit__(self, *exc):
        for owner, attr, value in self.saved:       # format before colour depth (EXR has no 8 bit)
            setattr(owner, attr, value)
        for o in self.scene.objects:
            if o.name in self.colors:
                o.color = self.colors[o.name]
        return False

    def render(self):
        """ids of the current frame."""
        bpy.ops.render.render(write_still=True)
        return self._read(self.filepath if self.filepath.endswith(".exr") else self.filepath + ".exr")

    def render_frames(self, start, end):
        """(frame, ids) for every frame start..end, from one animation render (the scene
        stays loaded between frames). The EXRs go to a folder next to filepath and are
        deleted once read."""
        s = self.scene
        folder = os.path.splitext(self.filepath)[0]
        saved = s.frame_start, s.frame_end
        s.render.filepath = os.path.join(folder, "####")
        s.frame_start, s.frame_end = start, end
        try:
            bpy.ops.render.render(animation=True)
            paths = {f: s.render.frame_path(frame=f) for f in range(start, end + 1)}
        finally:
            s.render.filepath = self.filepath
            s.frame_start, s.frame_end = saved
        for f, path in paths.items():
            ids = self._read(path)
            os.remove(path)
            yield f, ids
        if os.path.isdir(folder) and not os.listdir(folder):
            os.rmdir(folder)

    def _read(self, path):
        img = bpy.data.images.load(path, check_existing=False)
        W, H = img.size
        px = np.empty(W * H * 4, dtype=np.float32)
        img.pixels.foreach_get(px)
        bpy.data.images.remove(img)
        px = px.reshape(H, W, 4)[::-1]                   # top row first
        digits = np.clip(np.floor(px[..., :3] * _ID_LEVELS), 0, _ID_LEVELS - 1).astype(np.int64)
        ids = digits[..., 0] + _ID_LEVELS * digits[..., 1] + _ID_LEVELS ** 2 * digits[..., 2]
        ids[px[..., 3] < 0.5] = 0
        return ids


def id_extents(ids, n):
    """Pixel count and visible box (x0, y0, x1, y1, pixel edges) per id 0..n."""
    H, W = ids.shape
    flat = ids.ravel()
    pos = np.flatnonzero(flat)
    idx = flat[pos]
    ys, xs = np.divmod(pos, W)
    count = np.bincount(idx, minlength=n + 1)
    box = np.empty((n + 1, 4), dtype=np.int64)
    box[:, :2] = (W, H)
    box[:, 2:] = -1
    np.minimum.at(box[:, 0], idx, xs)
    np.minimum.at(box[:, 1], idx, ys)
    np.maximum.at(box[:, 2], idx, xs)
    np.maximum.at(box[:, 3], idx, ys)
    box[:, 2:] += 1
    return count, box


def bbox_2d_mask(obj, cam_obj, scene, cached, ids, obj_id, extents, box="visible",
                 min_in_frame=0.0, min_size=0.0):
    """Like bbox_2d_fast, but visibility from the id render: the share of the object's
    in-frame vertices whose pixel (3x3 neighbourhood) shows the object.
    box: "visible" = extent of the object's visible pixels, "full" = the whole
    projected object clipped to the image (as bbox_2d)."""
    W, H = render_size(scene)
    verts = cached
    if len(verts) == 0:
        return None
    ndc = project_points(verts, cam_obj, scene)
    front = ndc[:, 2] > 0
    if not front.any():
        return None
    ndc = ndc[front]

    x0, x1 = ndc[:, 0].min(), ndc[:, 0].max()
    y0, y1 = 1 - ndc[:, 1].max(), 1 - ndc[:, 1].min()
    full_area = (x1 - x0) * (y1 - y0)
    cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, 1), min(y1, 1)
    if cx1 <= cx0 or cy1 <= cy0:
        return None
    in_frame = float((cx1 - cx0) * (cy1 - cy0) / full_area) if full_area > 0 else 0.0
    if in_frame < min_in_frame:
        return None

    inside = (ndc[:, 0] >= 0) & (ndc[:, 0] <= 1) & (ndc[:, 1] >= 0) & (ndc[:, 1] <= 1)
    sample = ndc[inside]
    if len(sample) == 0:
        return None
    px = np.clip((sample[:, 0] * W).astype(np.int64), 0, W - 1)
    py = np.clip(((1 - sample[:, 1]) * H).astype(np.int64), 0, H - 1)
    seen = np.zeros(len(px), dtype=bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            seen |= ids[np.clip(py + dy, 0, H - 1), np.clip(px + dx, 0, W - 1)] == obj_id
    visibility = float(seen.mean())

    count, boxes = extents
    if box == "visible":
        if count[obj_id] == 0:
            return None
        bx = [float(v) for v in boxes[obj_id]]
    else:
        bx = [float(cx0 * W), float(cy0 * H), float(cx1 * W), float(cy1 * H)]
    if bx[2] - bx[0] < min_size or bx[3] - bx[1] < min_size:
        return None
    return {"bbox": bx, "in_frame": in_frame, "visibility": visibility, "pixels": int(count[obj_id])}


def frame_boxes(objects, cam_obj, scene=None, label_fn=None, min_visibility=0.1,
                min_in_frame=0.3, min_size=4, cache=None, ids=None, box="visible"):
    """All boxes for the current frame. Objects that are mostly hidden, mostly out of
    frame or smaller than min_size pixels are left out. min_visibility is one value
    or {class id: value}, e.g. {0: 0.25, 1: 0.5} to keep partly hidden fruits but
    only clearly visible leaves.
    Method: with ids (IdPass.render() of this frame, ids k + 1 = objects[k]) and cache
    the mask version bbox_2d_mask (box "visible" or "full"); with only cache the fast
    ray-cast bbox_2d_fast; without either the original bbox_2d."""
    scene = scene or bpy.context.scene
    label_fn = label_fn or (lambda obj: 0)
    depsgraph = bpy.context.evaluated_depsgraph_get() if cache is not None and ids is None else None
    extents = id_extents(ids, len(objects)) if ids is not None else None
    boxes = []
    for k, obj in enumerate(objects, start=1):
        cls = label_fn(obj)
        min_vis = min_visibility.get(cls, 0.0) if isinstance(min_visibility, dict) else min_visibility
        if ids is not None:
            if extents[0][k] == 0 and min_vis > 0:      # not a single visible pixel
                continue
            b = bbox_2d_mask(obj, cam_obj, scene, cache[obj.name], ids, k, extents, box,
                             min_in_frame=min_in_frame, min_size=min_size)
        elif cache is not None:
            b = bbox_2d_fast(obj, cam_obj, scene, cache[obj.name], depsgraph=depsgraph,
                             min_in_frame=min_in_frame, min_size=min_size)
        else:
            b = bbox_2d(obj, cam_obj, scene)
        if b is None or b["visibility"] < min_vis or b["in_frame"] < min_in_frame:
            continue
        x0, y0, x1, y1 = b["bbox"]
        if x1 - x0 < min_size or y1 - y0 < min_size:
            continue
        b["name"] = obj.name
        b["class_id"] = cls
        boxes.append(b)
    return boxes


def to_yolo(boxes, W, H):
    """YOLO lines: class cx cy w h, all normalised to 0-1."""
    lines = []
    for b in boxes:
        x0, y0, x1, y1 = b["bbox"]
        lines.append(f"{b['class_id']} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} "
                     f"{(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
    return "\n".join(lines)


def export_bboxes(camera, objects, out_dir, class_names=("pepper",), label_fn=None,
                  start=None, end=None, fast=True, method=None, box="visible", **filters):
    """Write labels for every frame from both stereo cameras, matching the image
    layout of Camera.render_SVframes (<out_dir>/left/0001.png -> left/0001.txt).

    camera     : camera.Camera instance (its stereo_cam is used too, if it has one)
    objects    : the objects to label (e.g. the peppers, not their stems)
    class_names: names for class ids 0, 1, ... (written to boxes.json and classes.txt)
    label_fn   : obj -> class id, default everything is class 0
    method     : "mask"  one flat id render per frame (Workbench), visibility by pixel
                         lookup, fastest; box "visible" = visible pixels, "full" = whole object
                 "fast"  vectorised projection + visibility ray casts (always "full" boxes)
                 "old"   the original per-vertex version
                 None    "fast" if fast else "old" (the earlier fast flag)
                 mask and fast cache the vertices: the objects must not move between frames
    filters    : min_visibility, min_in_frame, min_size (see frame_boxes)
    """
    method = method or ("fast" if fast else "old")
    if method in ("mask", "fast"):
        filters["cache"] = vertex_cache(objects)
    scene = bpy.context.scene
    start = scene.frame_start if start is None else start
    end = scene.frame_end if end is None else end
    W, H = render_size(scene)
    out_dir = bpy.path.abspath(out_dir)

    cams = {"left": camera.obj}
    if getattr(camera, "stereo_cam", None) is not None:
        cams["right"] = camera.stereo_cam.obj

    for side in cams:
        os.makedirs(os.path.join(out_dir, side), exist_ok=True)

    data = {"image_size": [W, H], "classes": list(class_names),
            "objects": {o.name: dict(o.get("pepper", {})) for o in objects},
            "frames": {}}
    id_pass = IdPass(objects, os.path.join(out_dir, "_ids.exr"), scene) if method == "mask" else None
    if id_pass:
        id_pass.__enter__()
    try:
        for side, cam_obj in cams.items():
            if id_pass:         # all frames of this camera's id masks in one animation render
                scene.camera = cam_obj
                frames = id_pass.render_frames(start, end)
            else:
                frames = ((frame, None) for frame in range(start, end + 1))
            for frame, ids in frames:
                scene.frame_set(frame)
                if ids is not None:
                    filters.update(ids=ids, box=box)
                boxes = frame_boxes(objects, cam_obj, scene, label_fn, **filters)
                with open(os.path.join(out_dir, side, f"{frame:04d}.txt"), "w") as f:
                    f.write(to_yolo(boxes, W, H))
                data["frames"][f"{side}/{frame:04d}"] = boxes
    finally:
        if id_pass:
            id_pass.__exit__(None, None, None)
            scene.camera = camera.obj
            if os.path.exists(id_pass.filepath):
                os.remove(id_pass.filepath)

    with open(os.path.join(out_dir, "boxes.json"), "w") as f:
        # Blender ID property arrays (e.g. pepper ripen_dir) -> plain lists
        json.dump(data, f, indent=1, default=lambda o: o.to_list() if hasattr(o, "to_list") else str(o))
    with open(os.path.join(out_dir, "classes.txt"), "w") as f:
        f.write("\n".join(class_names))
    return data


def draw_bboxes(image_path, boxes, out_path=None, color=(0, 1, 0, 1), thickness=2,
                normalized=False):
    """Draw boxes onto a rendered image to check the labels. Uses Blender's own
    image API, so no PIL/OpenCV is needed inside Blender.

    boxes     : dicts with "bbox" = (x_min, y_min, x_max, y_max), top-left origin,
                and optionally "color" to override `color` for that box
    normalized: True if the boxes are in 0-1 instead of pixels
    """
    img = bpy.data.images.load(bpy.path.abspath(image_path), check_existing=False)
    W, H = img.size
    px = np.array(img.pixels[:]).reshape(H, W, 4)   # rows are bottom-to-top
    for b in boxes:
        scale = (W, H, W, H) if normalized else (1, 1, 1, 1)
        x0, y0, x1, y1 = (int(round(v * s)) for v, s in zip(b["bbox"], scale))
        c = b.get("color", color)
        x0, x1 = np.clip([x0, x1 - 1], 0, W - 1)
        y0, y1 = np.clip([H - y1, H - 1 - y0], 0, H - 1)   # to bottom-up rows
        t = thickness
        px[y0:y0 + t, x0:x1 + 1] = c
        px[y1 - t + 1:y1 + 1, x0:x1 + 1] = c
        px[y0:y1 + 1, x0:x0 + t] = c
        px[y0:y1 + 1, x1 - t + 1:x1 + 1] = c
    img.pixels[:] = px.ravel()
    out_path = out_path or os.path.splitext(image_path)[0] + "_bbox.png"
    img.filepath_raw = bpy.path.abspath(out_path)
    img.file_format = 'PNG'
    img.save()
    bpy.data.images.remove(img)
    return out_path


# one colour per class id (RGBA), repeats if there are more classes
CLASS_COLORS = [(0, 1, 0, 1), (1, 0, 0, 1), (0, 0.4, 1, 1), (1, 1, 0, 1),
                (1, 0, 1, 1), (0, 1, 1, 1), (1, 0.5, 0, 1), (1, 1, 1, 1)]

def read_yolo_labels(txt_path):
    """Read a YOLO label file into boxes with normalised (x_min, y_min, x_max, y_max)."""
    boxes = []
    with open(bpy.path.abspath(txt_path)) as f:
        for line in f:
            if not line.strip():
                continue
            cls, cx, cy, w, h = line.split()[:5]
            cx, cy, w, h = float(cx), float(cy), float(w), float(h)
            boxes.append({"class_id": int(cls),
                          "bbox": [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]})
    return boxes

def draw_yolo_labels(image_path, txt_path, out_path=None, colors=CLASS_COLORS, thickness=2):
    """Draw the boxes from a YOLO .txt file onto its image, coloured by class.
    Saves to out_path (default <image>_bbox.png) and returns that path."""
    boxes = read_yolo_labels(txt_path)
    for b in boxes:
        b["color"] = colors[b["class_id"] % len(colors)]
    return draw_bboxes(image_path, boxes, out_path, thickness=thickness, normalized=True)

def draw_yolo_folder(image_dir, label_dir=None, out_dir=None, thickness=2):
    """draw_yolo_labels for every .png in image_dir that has a matching .txt in
    label_dir (default: same folder). Results go to out_dir (default <image_dir>_bbox)."""
    image_dir = bpy.path.abspath(image_dir)
    label_dir = bpy.path.abspath(label_dir) if label_dir else image_dir
    out_dir = bpy.path.abspath(out_dir) if out_dir else image_dir.rstrip("/") + "_bbox"
    os.makedirs(out_dir, exist_ok=True)
    done = 0
    for name in sorted(os.listdir(image_dir)):
        stem, ext = os.path.splitext(name)
        txt = os.path.join(label_dir, stem + ".txt")
        if ext.lower() != ".png" or not os.path.exists(txt):
            continue
        draw_yolo_labels(os.path.join(image_dir, name), txt,
                         os.path.join(out_dir, name), thickness=thickness)
        done += 1
    print(f"Drew boxes on {done} images -> {out_dir}")
    return out_dir
