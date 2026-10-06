""" Notes
- After changes to imported files, reset the blender PY terminal/prosess
- BPY issues, must run through "Blender: run script" to work

"""

## 1.Libs ---------------------------------------------------------#
import sys
import os
# Fixing script finding due to blender PY module issues
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.append(script_dir)
import blendVSC_test as shelf
from scene_reset import full_reset
from camera import Camera
import bpy # pyright: ignore[reportMissingModuleSource]
import numpy as np
from plant import StemLevel, SpacingConstraints, remove_collection, PlantStemGenerator

## 2. Shelf -----------------------------------------------------#
full_reset()
OFFSHOOT = "OFFSHOOT"
LEAF = "LEAF"
FRUIT = "FRUIT"
NONE = "NONE"
OFFSPRING_TYPES = (OFFSHOOT, LEAF, FRUIT, NONE)


main_stem = StemLevel(
    length=(2.5, 3.5), base_radius=0.05, segments=30, wander=4.0, tropism=0.08,
    node_count={6: 1, 7: 2, 8: 2, 9: 1},
    spacing=SpacingConstraints(start_margin=0.2, end_margin=0.08, min_gap=0.15),
    # main stem -> offspring
    offspring={OFFSHOOT: 0.45, LEAF: 0.45, FRUIT: 0.0, NONE: 0.10},
    leaf_size=(0.25, 0.4),
)
offshoot = StemLevel(
    length=(0.9, 1.5), length_falloff=0.6, base_radius=0.025, radius_ratio=0.6,
    segments=16, wander=9.0, tropism=0.05,
    node_count={3: 1, 4: 2, 5: 1},
    spacing=SpacingConstraints(start_margin=0.2, min_gap=0.08, elevation_range=(30.0, 60.0)),
    # off shoot -> offspring
    offspring={OFFSHOOT: 0.25, LEAF: 0.5, FRUIT: 0.2, NONE: 0.05},
    leaf_size=(0.18, 0.3), fruit_size=(0.04, 0.07),
)
twig = StemLevel(
    length=(0.3, 0.6), length_falloff=0.4, base_radius=0.012, radius_ratio=0.7,
    segments=8, wander=12.0, tropism=-0.02,
    node_count={2: 1, 3: 2},
    spacing=SpacingConstraints(start_margin=0.25, min_gap=0.05, elevation_range=(25.0, 55.0),
                                clearance_probe=0.15, min_probe_distance_3d=0.08),
    # off shoot of off shoot -> offspring (no further branching)
    offspring={OFFSHOOT: 0.0, LEAF: 0.6, FRUIT: 0.35, NONE: 0.05},
    leaf_size=(0.12, 0.2), fruit_size=(0.03, 0.05),
)

remove_collection("Plant")
gen = PlantStemGenerator(levels=[main_stem, offshoot, twig], max_depth=2, seed=1)
gen.generate()
gen.build("Plant")
print(gen.summary())