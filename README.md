# Synthetic bell pepper plants: generating plants, scenes and labelled images

This repository builds random red bell pepper plants in Blender, places them in a
vertical-farm grow room or a greenhouse, renders camera shots of them and writes
YOLO bounding-box labels for the fruits and leaves. The images are used to train
the fruit detector in `yolo.py`.

Everything is driven from one script, `main.py`. You choose the settings at the
top of the file and run it inside Blender.

---

## 1. Requirements

| What | Version / notes |
|------|-----------------|
| Blender | **5.2.x** (tested with 5.2.3). Older versions (e.g. the system 4.0) use the old EEVEE and give different results and timings. |
| Python packages for generation | None to install: the scripts only use `bpy`, `mathutils` and `numpy`, which ship with Blender. |
| VS Code (optional) | The *Blender Development* extension, with its Blender executable set to the 5.2 binary. |
| Training / evaluation (optional) | The project venv `.venv/` (ultralytics, torch, opencv). Not needed to generate images. |

`fake_bpy_module` is installed in `.venv` only so the editor can autocomplete `bpy`. The scripts
cannot run outside Blender.

---

## 2. Running the generator

### Option A: from VS Code (interactive, to look at the scene)

1. Open the project folder in VS Code.
2. Run **Blender: Start** from the command palette. A Blender window opens.
3. Open `main.py` and run **Blender: Run Script**.
4. The scene appears in Blender. With `RENDER = False` (the default) the script stops
   here, so you can inspect the plants and scrub the timeline to see the keyed camera shots.

The scripts must be started through *Blender: Run Script*. Pressing the normal Python
run button in VS Code fails because `bpy` only exists inside Blender.

**After you edit any module other than `main.py`** (`plant.py`, `leaf.py`, `greenhouse.py`, ...),
restart Blender (or its Python process). Blender keeps already-imported modules in memory, so
your changes are not picked up until it restarts.

### Option B: headless (for rendering datasets)

```bash
<path-to-blender-5.2>/blender -b --factory-startup --python main.py
```

- `-b` runs without a window, `--factory-startup` ignores your personal Blender settings.
- Set `RENDER = True` (and normally `EXPORT_LABELS = True`) first. Without rendering, a
  headless run builds the scene and then exits without saving anything.
- The console prints the seed, the plants that were made, and the timing for each step.

### Option C: from Blender's own text editor

Open `main.py` in Blender's *Scripting* tab and press **Alt+P**. This works the same as Option A.

---

## 3. Settings in `main.py`

All settings are in section *2.Settings* at the top of `main.py`.

### What to build and render

| Setting | Default | Meaning |
|---------|---------|---------|
| `SCENE_IDS` | `[0]` | Which scenes to build, as indices into `SCENES`: `0` = grow room, `1` = greenhouse. A scene can be listed several times: `[0, 0, 1]` builds two different grow rooms and one greenhouse. |
| `RENDER` | `False` | `False` only builds the scene in Blender. `True` renders the images. |
| `EXPORT_LABELS` | `False` | Write YOLO labels and `boxes.json` next to the images (only when `RENDER = True`). |
| `DRAW_BOXES` | `False` | Also save copies of the images with the label boxes drawn on them (`left_bbox/`), to check the labels. |
| `SEED` | `None` | `None` gives new random scenes each run. The seed that was used is printed at the start; put that number here to rebuild exactly the same scenes. |
| `OUT_DIR` | `renders/dataset` | Where images and labels are written. |

### Plants

| Setting | Default | Meaning |
|---------|---------|---------|
| `NR_PLANTS` | `3` | Plants in the greenhouse scene. The grow room fills a whole shelf section, however many holes it has. |
| `MAX_PLANT_HEIGHT` | `0.8` | Maximum plant height in metres, leaves included (fits under the LEDs of a grow room shelf). |
| `LEAF_RESOLUTION` | `0.5` | Mesh detail of the leaves. `1.0` has about four times the faces and is much slower. |
| `LEAF_MATERIALS` | `(8, 4)` | Leaves share materials: 8 age groups × 4 variants. `None` gives each leaf its own material (slow). |
| `CHECK_OVERLAPS` | `True` | Plants grow around the room and around each other, and a last pass removes peppers or leaves that still intersect something. Turning this off is faster but gives peppers inside stems and shelves. |
| `FILL_SHELVES` | `False` | Grow room only: fill every other section of every rack and story with linked copies of the camera section's plants. This makes the background look like a full farm and costs almost no extra memory. |

### Camera and rendering

| Setting | Default | Meaning |
|---------|---------|---------|
| `SHOTS` | `{"close": 3, "mid": 3, "far": 4}` | Number of shots of each kind per scene. *close*: one pepper or upper leaf at 0.25–0.4 m. *mid*: one whole plant. *far*: all plants. The shots come in random order. |
| `RESOLUTION` | `(1280, 720)` | Image size in pixels. |
| `RENDER_SAMPLES` | `64` | EEVEE samples per image. Lower values (16, 8) render 2–3× faster but are noisier. |
| `SHADOW_RAYS`, `SHADOW_STEPS` | `3`, `12` | Soft-shadow quality. The default of 1 ray leaves speckles on shelves and leaves. |
| `STEREO` | `False` | Also render a right-eye image for every shot (6 cm baseline), into `right/`. |

### Labels

| Setting | Default | Meaning |
|---------|---------|---------|
| `LABEL_METHOD` | `"mask"` | How visibility is measured. `"mask"`: a flat object-ID render per image (fastest, recommended). `"fast"`: ray casts. `"old"`: the original per-vertex code. |
| `BOX_MODE` | `"visible"` | `"mask"` method only. `"visible"`: the box covers the visible part of the object. `"full"`: the box covers the whole object, hidden parts included. |
| `LABEL_FILTERS` | see file | `min_visibility`: the share of an object that must be visible to get a label (fruit 25 %, leaf 50 %). `min_size`: the smallest box side in pixels. |

---

## 4. Output

For each entry in `SCENE_IDS` (numbered `k = 0, 1, 2, ...` in list order):

```
renders/dataset/
└── scene_<k>/
    ├── left/
    │   ├── 0001.png        rendered image
    │   ├── 0001.txt        YOLO labels: "class cx cy w h", normalised 0–1
    │   └── ...
    ├── right/              only with STEREO = True
    ├── left_bbox/          only with DRAW_BOXES = True
    ├── classes.txt         class names: 0 fruit, 1 leaf
    └── boxes.json          pixel boxes, visibility per object, and the parameters of every pepper
                            (ripeness, size, ...)
```

**Each run writes again from `scene_0`.** A second run with the same `OUT_DIR` overwrites the
first. For a large dataset, give every run its own `OUT_DIR`, or move the results away between runs.

---

## 5. Making a larger dataset

1. Set `RENDER = True` and `EXPORT_LABELS = True`.
2. Set how many images you want from each scene with `SHOTS`, for example `{"close": 150, "mid": 150, "far": 200}`
   for 500 images per scene. Every image in a scene shows the same plants, so many scenes with
   fewer shots give more variety than a few scenes with many shots.
3. Set how many scenes you want with `SCENE_IDS`, for example `SCENE_IDS = [0] * 20` for 20 different grow rooms,
   or `[0] * 15 + [1] * 5` for a mix.
4. Run headless (Option B) and keep the log:
   ```bash
   <path-to-blender-5.2>/blender -b --factory-startup --python main.py 2>&1 | tee render.log
   ```
5. Check a few scenes with `DRAW_BOXES = True`, or with `draw_yolo_folder()` from `bbox.py`.

The scene is fully cleared (`scene_reset.full_reset`) before every new scene, so memory does not
build up during long runs.

---

## 6. Testing parts on their own

Every generator module can also run by itself (with *Blender: Run Script* or Alt+P), so you can
work on one part without building a whole scene:

| File | What running it does |
|------|----------------------|
| `plant.py` | Builds one random plant for each preset in `PLANT_TYPES`. |
| `pepper.py` | Renders a grid of 12 random peppers sorted by ripeness to `renders/pepper_test.png`. |
| `stem.py` | Grows 4 bare stem systems side by side. |
| `greenhouse.py` | Builds a random grow room and renders it from the door and from the back wall. |
| `cameraWalk.py` | Random-walk camera around an object, for quick turntable renders. |

`leaf.py` has no test run of its own; its leaves are made through `plant.py`.

---

## 7. How the generator is built

```
main.py            settings, scene builders, plant placement, camera shots, render + labels
├── greenhouse.py  random 6 × 6 m grow room: walls, door, racks, slabs with plant holes, LED bars, fans
├── blendVSC_test.py   simple shelf and helper functions (collections, colour materials)
├── plant.py       a whole plant: grows stems, then places fruits and leaves at the nodes
│   ├── stem.py    stems: curved centre lines, nodes, splits, side shoots
│   ├── leaf.py    leaves: outline, bending, veins, ageing colour
│   └── pepper.py  bell peppers: lobed body, stem and calyx, ripeness colour
├── collision.py   keeps stems, leaves and peppers out of each other and the room
├── camera.py      camera (and stereo rig) keyframing and rendering
├── bbox.py        bounding boxes, visibility filtering, YOLO label files
└── scene_reset.py clears the scene and frees memory between scenes
```

The shape of the plants is controlled by the **presets**. These are dictionaries of
`(min, max)` ranges or `{option: weight}` choices that are sampled for every new plant:

| Preset dictionary | File | Controls |
|-------------------|------|----------|
| `PLANT_TYPES` | `plant.py` | Branching depth, chances of leaf / fruit / side shoot per node, number of fruits, ripeness range. |
| `STEM_TYPES` | `stem.py` | Stem length, thickness, curvature, split chance. |
| `SPECIES` | `leaf.py` | Leaf shape, size, folding, colour. |
| `PEPPER_TYPES` | `pepper.py` | Pepper size, lobes, shape, colour, ripeness. |

To change how the plants look, edit these ranges rather than the code. The full list of plant
parameters, with comments, is in the `PlantParams` dataclass in `plant.py`.

The project only covers **red bell peppers**: no elongated or mini types, and no yellow, orange or
chocolate varieties.

---

## 8. After generating: training the detector

Training is done outside Blender, with the project venv:

```bash
.venv/bin/python yolo.py train          # build train/val/test splits per scene, then train
.venv/bin/python yolo.py val            # score best.pt on the held-out test scenes
.venv/bin/python yolo.py predict <img|dir|video>
```

Set `DATA_ROOTS` in `yolo.py` to the folders that contain your `scene_<k>/` directories. Splits
are made per scene, not per image, because images of the same scene show the same plants.

---

## 9. Troubleshooting

| Problem | Fix |
|---------|-----|
| `ModuleNotFoundError: No module named 'bpy'` | You ran the script with normal Python. Run it inside Blender (see section 2). |
| Edits to `plant.py` (or another module) have no effect | Restart Blender. Imported modules stay cached in its Python process. |
| Headless run finishes but no images appear | Set `RENDER = True`. |
| Images look very different or render slowly | Check that you are using Blender 5.2 and not an older system Blender. |
| Peppers stick into stems or shelves | Keep `CHECK_OVERLAPS = True`. |
| Run is slow or uses too much memory | Lower `LEAF_RESOLUTION` and `RENDER_SAMPLES`, keep `LEAF_MATERIALS` set, and use `FILL_SHELVES` (linked copies) rather than more unique plants. |
| You want the same scene again | Copy the `Seed ...` number from the console into `SEED`. |
