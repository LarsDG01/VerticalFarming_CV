""" Notes
2D bounding boxes for CV training data.
Projects every vertex of an object (and its children, e.g. the pepper stem) into a
camera to get a tight box, clips it to the image and checks how much of the object
is actually visible (ray casts, so peppers hidden behind poles/boards/other peppers
are flagged or dropped).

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


def _world_verts(obj, include_children=True):
    """World-space vertex positions of obj (+ children), as an (N, 3) array."""
    pts = []
    for o in [obj] + (list(obj.children_recursive) if include_children else []):
        if o.type != 'MESH':
            continue
        co = np.empty(len(o.data.vertices) * 3)
        o.data.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        M = np.array(o.matrix_world)
        pts.append(co @ M[:3, :3].T + M[:3, 3])
    return np.vstack(pts) if pts else np.zeros((0, 3))


def visible_fraction(obj, cam_obj, verts, scene=None, max_samples=150):
    """Fraction of sampled in-frame vertices that the camera can see
    (ray from the camera hits obj or one of its children first)."""
    scene = scene or bpy.context.scene
    depsgraph = bpy.context.evaluated_depsgraph_get()
    own = {obj.name} | {c.name for c in obj.children_recursive}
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
        if not hit or hit_obj.name in own or (loc - target).length < 1e-3:
            seen += 1
    n = len(verts[::step])
    return seen / n if n else 0.0


def bbox_2d(obj, cam_obj, scene=None, include_children=True, check_visibility=True):
    """Pixel box (x_min, y_min, x_max, y_max) of obj in cam_obj's image, top-left origin.

    Returns a dict with the box, how much of the box lies inside the image
    ("in_frame") and how much of the object is not occluded ("visibility"),
    or None if the object is completely outside the image or behind the camera.
    """
    scene = scene or bpy.context.scene
    W, H = render_size(scene)
    verts = _world_verts(obj, include_children)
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
    visibility = (visible_fraction(obj, cam_obj, verts[inside], scene)
                  if check_visibility and inside.any() else float(inside.any()))

    return {
        "bbox": [cx0 * W, cy0 * H, cx1 * W, cy1 * H],
        "in_frame": float((cx1 - cx0) * (cy1 - cy0) / full_area) if full_area > 0 else 0.0,
        "visibility": visibility,
    }


def frame_boxes(objects, cam_obj, scene=None, label_fn=None, min_visibility=0.1,
                min_in_frame=0.3, min_size=4):
    """All boxes for the current frame. Objects that are mostly hidden, mostly out of
    frame or smaller than min_size pixels are left out."""
    scene = scene or bpy.context.scene
    label_fn = label_fn or (lambda obj: 0)
    boxes = []
    for obj in objects:
        b = bbox_2d(obj, cam_obj, scene)
        if b is None or b["visibility"] < min_visibility or b["in_frame"] < min_in_frame:
            continue
        x0, y0, x1, y1 = b["bbox"]
        if x1 - x0 < min_size or y1 - y0 < min_size:
            continue
        b["name"] = obj.name
        b["class_id"] = label_fn(obj)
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
                  start=None, end=None, **filters):
    """Write labels for every frame from both stereo cameras, matching the image
    layout of Camera.render_SVframes (<out_dir>/left/0001.png -> left/0001.txt).

    camera     : camera.Camera instance (its stereo_cam is used too, if it has one)
    objects    : the objects to label (e.g. the peppers, not their stems)
    class_names: names for class ids 0, 1, ... (written to boxes.json and classes.txt)
    label_fn   : obj -> class id, default everything is class 0
    filters    : min_visibility, min_in_frame, min_size (see frame_boxes)
    """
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
    for frame in range(start, end + 1):
        scene.frame_set(frame)
        for side, cam_obj in cams.items():
            boxes = frame_boxes(objects, cam_obj, scene, label_fn, **filters)
            with open(os.path.join(out_dir, side, f"{frame:04d}.txt"), "w") as f:
                f.write(to_yolo(boxes, W, H))
            data["frames"][f"{side}/{frame:04d}"] = boxes

    with open(os.path.join(out_dir, "boxes.json"), "w") as f:
        json.dump(data, f, indent=1)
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
