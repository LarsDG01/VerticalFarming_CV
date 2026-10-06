"""
Full scene reset utility for Blender dataset-generation pipelines.

Why this matters for batch rendering:
When you loop "generate plant -> render -> generate next plant -> render"
hundreds or thousands of times for a dataset, simply removing objects is
NOT enough. Blender keeps the underlying data-blocks (meshes, curves,
materials, images) alive in memory as long as anything references them,
and stray orphaned data accumulates run after run, slowly bloating the
.blend file and eventually slowing down or crashing long batch jobs.

full_reset() clears every object from the scene and then purges orphaned
data-blocks, so each generation cycle starts from a truly clean slate.

Usage:
    from scene_reset import full_reset
    full_reset()                       # wipe everything, keep default scene
    full_reset(keep_camera=True)       # wipe everything except the active camera
    full_reset(keep_camera=True, keep_lights=True)

Or just paste full_reset() into the top of your existing shelf/plant
scripts and call it before build_shelf() / build_plant().
"""

import bpy


def full_reset(keep_camera=False, keep_lights=False, purge_orphans=True):
    """Remove every object and collection from the scene, then purge
    orphaned data-blocks left behind (meshes, curves, materials, images).

    Args:
        keep_camera: if True, don't delete camera objects.
        keep_lights: if True, don't delete light objects.
        purge_orphans: if True, run Blender's orphan-data purge afterward
            to free memory from data-blocks with zero remaining users.
    """
    # ---- 1. Remove objects ----
    for obj in list(bpy.data.objects):
        if keep_camera and obj.type == "CAMERA":
            continue
        if keep_lights and obj.type == "LIGHT":
            continue
        bpy.data.objects.remove(obj, do_unlink=True)

    # ---- 2. Remove collections (except the scene's master collection,
    #         which Blender doesn't allow you to delete) ----
    for collection in list(bpy.data.collections):
        # Only remove collections that are now empty of objects and
        # child collections, so we don't nuke something still in use
        # by the exception cases above (e.g. a kept camera's collection).
        if len(collection.objects) == 0 and len(collection.children) == 0:
            bpy.data.collections.remove(collection)

    # ---- 3. Purge orphaned data-blocks ----
    if purge_orphans:
        # do_local_ids purges data with zero users; running it a couple of
        # times in a row catches data that only became orphaned as a
        # side effect of the first pass (e.g. a mesh freed after its
        # object was deleted, then its now-unused material).
        for _ in range(2):
            bpy.ops.outliner.orphans_purge(
                do_local_ids=True, do_linked_ids=True, do_recursive=True
            )

    print(
        f"Full reset complete "
        f"(kept_camera={keep_camera}, kept_lights={keep_lights})."
    )


if __name__ == "__main__":
    full_reset()