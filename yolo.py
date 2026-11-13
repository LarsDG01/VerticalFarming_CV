""" Notes
Trains a YOLO26 detector on the Blender renders from main.py, for the classes in CLASSES
(first model: fruit only).

Expects the layout written by main.py / bbox.py:
    <DATA_ROOT>/scene_<i>/left/0001.png + 0001.txt   (YOLO labels, classes 0 fruit, 1 leaf)
No images are copied. With all classes, the splits list the original images and Ultralytics
reads the .txt next to each one. With a subset (e.g. fruit only), a mirror is built in
yolo_data/<classes>/: images/ holds symlinks to the renders, labels/ the label files with only
the kept classes (renumbered from 0). The other objects (leaves) then count as background.

Train / val / test are split per SCENE, not per image: the 500 shots of a scene show the
same plants, so an image split would put near copies in val and inflate the scores.

Run with the project venv (not Blender):
    .venv/bin/python yolo.py train                 # build splits + train
    .venv/bin/python yolo.py train --resume        # continue the last run
    .venv/bin/python yolo.py val                   # score best.pt on the held-out test scenes
    .venv/bin/python yolo.py predict <img/dir/vid> # draw detections, saved under runs/
    .venv/bin/python yolo.py predict test --n 100  # same, on 100 images spread over the test scenes
"""

# 1.Libs ---------------------------------------------------------#
import os
import sys
import glob
import random
import argparse

script_dir = os.path.dirname(os.path.abspath(__file__))


# 2.Settings -----------------------------------------------------#
DATA_ROOTS = [              # folders holding scene_<i>/ dirs, all scenes are pooled
    "/home/lars/Documents/VF_CF_images/renders_31k/dataset",
]
SOURCE_CLASSES = ["fruit", "leaf"]  # class ids as written in the render labels (bbox.py)
CLASSES = ["fruit"]         # classes this model detects, a subset of SOURCE_CLASSES
MODEL = "yolo26s.pt"        # n / s / m / l / x; COCO-pretrained start. s fits 8 GB at 960 px

TAG = "_".join(CLASSES)     # e.g. "fruit" / "fruit_leaf", keeps data and runs per class set apart
SPLIT_DIR = os.path.join(script_dir, "yolo_data", TAG)  # train/val/test.txt + data.yaml (+ mirror)
RUNS_DIR = os.path.join(script_dir, "runs")             # Ultralytics output (weights, plots)
RUN_NAME = f"{os.path.splitext(MODEL)[0]}_{TAG}"        # e.g. runs/yolo26s_fruit
SPLIT = (0.8, 0.1, 0.1)     # share of scenes for train, val, test
SPLIT_SEED = 0              # same seed = same scenes held out (keep fixed to compare runs)

EPOCHS = 60                 # fruit, s, 960 px, RTX 3070 (batch 5): ~10-15 min per epoch + ~30 s val
FRACTION = 1.0              # share of the train images used, e.g. 0.2 for a quick experiment
IMGSZ = 960                 # renders are 1280x720; leaves can be ~10 px, so don't go much lower
BATCH = 0.70                # <1 = AutoBatch to this share of GPU memory, or an int batch size
WORKERS = 8
PATIENCE = 15               # stop when val mAP hasn't improved for this many epochs
MAX_DET = 700              # max boxes per image: up to ~550 with leaves, at most 40 fruit
CACHE = False               # 31k images = ~54 GB, too big for RAM; "disk" writes .npy next to images
DEVICE = 0                  # GPU index, or "cpu"
CONF = 0.25                 # predict confidence threshold


# 3.Dataset ------------------------------------------------------#
def find_scenes(roots):
    """All scene dirs that hold at least one labelled image, sorted for a stable split."""
    scenes = []
    for root in roots:
        for d in sorted(glob.glob(os.path.join(root, "scene_*"))):
            if glob.glob(os.path.join(d, "left", "*.txt")):
                scenes.append(d)
    if not scenes:
        sys.exit(f"No scene_*/left/*.txt found under {roots}")
    return scenes


def scene_images(scene):
    """Images of a scene that have a label file (empty file = background image, kept)."""
    imgs = sorted(glob.glob(os.path.join(scene, "left", "*.png")))
    return [p for p in imgs if os.path.exists(os.path.splitext(p)[0] + ".txt")]


def class_map():
    """Source class id -> model class id, for the classes kept in CLASSES."""
    unknown = set(CLASSES) - set(SOURCE_CLASSES)
    if unknown:
        sys.exit(f"CLASSES {sorted(unknown)} not in SOURCE_CLASSES {SOURCE_CLASSES}")
    return {SOURCE_CLASSES.index(c): i for i, c in enumerate(CLASSES)}


def mirror_image(img, root_i, out_dir, remap):
    """Symlink img into out_dir/images/ and write its label with only the kept classes to the
    matching out_dir/labels/ path. Returns the symlink path (what the split lists)."""
    scene = os.path.basename(os.path.dirname(os.path.dirname(img)))
    rel = os.path.join(f"{root_i}_{scene}", os.path.basename(img))    # root index: unique scenes
    link = os.path.join(out_dir, "images", rel)
    label = os.path.join(out_dir, "labels", os.path.splitext(rel)[0] + ".txt")
    os.makedirs(os.path.dirname(link), exist_ok=True)
    os.makedirs(os.path.dirname(label), exist_ok=True)
    if os.path.islink(link) and os.readlink(link) != img:
        os.remove(link)
    if not os.path.islink(link):
        os.symlink(img, link)
    lines = []
    with open(os.path.splitext(img)[0] + ".txt") as f:
        for line in f:
            parts = line.split()
            if parts and int(parts[0]) in remap:
                lines.append(" ".join([str(remap[int(parts[0])])] + parts[1:]))
    with open(label, "w") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))
    return link


def build_splits(roots=DATA_ROOTS, out_dir=SPLIT_DIR, split=SPLIT, seed=SPLIT_SEED):
    """Write train/val/test.txt (absolute image paths) and data.yaml, split per scene.
    Returns the data.yaml path."""
    remap = class_map()
    use_mirror = remap != {i: i for i in range(len(SOURCE_CLASSES))}
    scenes = [(i, d) for i, root in enumerate(roots) for d in find_scenes([root])]
    random.Random(seed).shuffle(scenes)
    n = len(scenes)
    n_val = max(1, round(n * split[1]))
    n_test = max(1, round(n * split[2])) if split[2] > 0 else 0
    parts = {
        "val": scenes[:n_val],
        "test": scenes[n_val:n_val + n_test],
        "train": scenes[n_val + n_test:],
    }
    os.makedirs(out_dir, exist_ok=True)
    if use_mirror:
        print(f"Writing {TAG} labels to {out_dir}/labels (images are symlinks) ...")
    for name, dirs in parts.items():
        imgs = [p for i, d in dirs for p in scene_images(d)]
        if use_mirror:
            imgs = [mirror_image(p, i, out_dir, remap) for i, d in dirs for p in scene_images(d)]
        with open(os.path.join(out_dir, f"{name}.txt"), "w") as f:
            f.write("\n".join(imgs) + "\n")
        names = ", ".join(os.path.basename(d) for i, d in sorted(dirs, key=lambda s: s[1]))
        print(f"{name:5s}: {len(dirs):3d} scenes, {len(imgs):6d} images  "
              f"({names if name != 'train' else '...'})")

    yaml_path = os.path.join(out_dir, "data.yaml")
    with open(yaml_path, "w") as f:
        f.write(f"path: {out_dir}\n")
        f.write("train: train.txt\nval: val.txt\n")
        if parts["test"]:
            f.write("test: test.txt\n")
        f.write("names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)))
    return yaml_path


# 4.Train / eval / predict ---------------------------------------#
def best_weights():
    path = os.path.join(RUNS_DIR, RUN_NAME, "weights", "best.pt")
    if not os.path.exists(path):
        sys.exit(f"No trained weights at {path}, run `yolo.py train` first")
    return path


def train(resume=False):
    from ultralytics import YOLO
    if resume:
        last = os.path.join(RUNS_DIR, RUN_NAME, "weights", "last.pt")
        return YOLO(last).train(resume=True)

    data = build_splits()
    model = YOLO(MODEL)
    return model.train(
        data=data,
        epochs=EPOCHS,
        fraction=FRACTION,
        imgsz=IMGSZ,
        batch=BATCH,
        workers=WORKERS,
        device=DEVICE,
        patience=PATIENCE,
        cache=CACHE,
        max_det=MAX_DET,
        project=RUNS_DIR,
        name=RUN_NAME,
        exist_ok=True,       # keep one folder per RUN_NAME (rename RUN_NAME for a new experiment)
        plots=True,
        # augmentations on top of the defaults (mosaic, flips, HSV): renders are clean,
        # so a bit more colour / scale jitter helps toward real camera images
        hsv_h=0.015, hsv_s=0.6, hsv_v=0.5,
        scale=0.5,
        degrees=5.0,
        close_mosaic=10,
    )


def validate(split="test", weights=None):
    from ultralytics import YOLO
    data = os.path.join(SPLIT_DIR, "data.yaml")
    if not os.path.exists(data):
        data = build_splits()
    model = YOLO(weights or best_weights())
    metrics = model.val(data=data, split=split, imgsz=IMGSZ, batch=8, max_det=MAX_DET,
                        device=DEVICE, project=RUNS_DIR, name=f"{RUN_NAME}_{split}", exist_ok=True)
    print(f"{split}: mAP50 {metrics.box.map50:.3f}  mAP50-95 {metrics.box.map:.3f}")
    for i, c in enumerate(CLASSES):
        print(f"  {c:6s} mAP50 {metrics.box.ap50[i]:.3f}  mAP50-95 {metrics.box.maps[i]:.3f}")
    return metrics


def sample_split(split, n):
    """n images spread evenly over a split (all its scenes), symlinked into one folder with
    unique names (<scene>_<frame>.png, every scene has a 0001.png). Returns the folder."""
    with open(os.path.join(SPLIT_DIR, f"{split}.txt")) as f:
        imgs = [l.strip() for l in f if l.strip()]
    step = max(1, len(imgs) // n)
    picks = imgs[::step][:n]
    out = os.path.join(SPLIT_DIR, f"{split}_sample{n}")
    if os.path.isdir(out):
        for old in os.listdir(out):
            os.remove(os.path.join(out, old))
    os.makedirs(out, exist_ok=True)
    for p in picks:
        scene = os.path.basename(os.path.dirname(p))
        if scene == "left":     # original layout: .../scene_<i>/left/0001.png
            scene = os.path.basename(os.path.dirname(os.path.dirname(p)))
        os.symlink(os.path.realpath(p), os.path.join(out, f"{scene}_{os.path.basename(p)}"))
    print(f"Sampled {len(picks)} {split} images into {out}")
    return out


def predict(source, weights=None, conf=CONF, n=None):
    """source: image / folder / video, or a split name (train/val/test) with n = images to sample."""
    from ultralytics import YOLO
    name = f"{RUN_NAME}_predict"
    if source in ("train", "val", "test"):
        name = f"{RUN_NAME}_predict_{source}"
        source = sample_split(source, n or 100)
    model = YOLO(weights or best_weights())
    results = model.predict(source=source, imgsz=IMGSZ, conf=conf, max_det=MAX_DET, device=DEVICE,
                            save=True, project=RUNS_DIR, name=name, exist_ok=True,
                            line_width=2, stream=True, verbose=False)
    count = boxes = 0
    for r in results:
        count += 1
        boxes += len(r.boxes)
    print(f"Drew {boxes} boxes on {count} images -> {os.path.join(RUNS_DIR, name)}")


# 5.Main ---------------------------------------------------------#
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=f"YOLO26 {TAG} detector on the Blender renders")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("split", help="only (re)write the scene splits and data.yaml")
    p = sub.add_parser("train", help="build splits and train")
    p.add_argument("--resume", action="store_true", help="continue the last run of RUN_NAME")
    p = sub.add_parser("val", help="score the trained model")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--weights", default=None)
    p = sub.add_parser("predict", help="run the model on images / a folder / a video, "
                                          "or a sample of a split: predict test --n 100")
    p.add_argument("source")
    p.add_argument("--weights", default=None)
    p.add_argument("--conf", type=float, default=CONF)
    p.add_argument("--n", type=int, default=100, help="images sampled when source is a split")
    args = ap.parse_args()

    if args.cmd == "split":
        build_splits()
    elif args.cmd == "train":
        train(resume=args.resume)
    elif args.cmd == "val":
        validate(split=args.split, weights=args.weights)
    elif args.cmd == "predict":
        predict(args.source, weights=args.weights, conf=args.conf, n=args.n)
