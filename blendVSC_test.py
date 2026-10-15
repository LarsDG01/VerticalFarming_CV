# Libs ---------------------------------------------------------#

# pyright: reportMissingModuleSource=false
import bpy  # type: ignore[import-not-found]
#from scene_reset import full_reset
import numpy as np
from mathutils import Vector  # type: ignore[import-not-found]
import sys
import os
# Fixing script finding due to blender PY module issues
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.append(script_dir)
pi = np.pi

#--------------------------------------------------------------#

def createCollection(name):
    for col in bpy.context.scene.collection.children:
        if name == col.name:
            return col
    newCol = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(newCol)
    return newCol

def linkObj(obj, collection):
    # unlink from wherever it currently is (usually the default Scene
    # Collection it gets auto-linked to on creation) before linking it
    # to the intended collection, so it doesn't end up in both.
    for coll in list(obj.users_collection):
        coll.objects.unlink(obj)
    collection.objects.link(obj)

def unLink(obj, collection):
    for objI in collection.objects:
        if objI.name == obj.name:
            collection.objects.unlink(obj)

def createShelfCompartment(pos, scale, name, collection = None):
    bpy.ops.mesh.primitive_cube_add(size = 1, location = pos)
    shelf = bpy.context.active_object
    shelf.name = name
    shelf.scale = scale
    if collection != None:
        linkObj(obj = shelf, collection= collection)
    return shelf

# Automatically moves z -> sylinder is over z = 0 when creating pole
def createPole(name, pos = (0,0,0), scale = (1,1,1), collection = None):
    bpy.ops.mesh.primitive_cylinder_add(location = pos)
    pole = bpy.context.active_object
    pole.name = name
    pole.scale = scale
    posZ_scaled = (pos[0], pos[1], pos[2] + scale[2])
    pole.location = posZ_scaled
    linkObj(obj = pole, collection= collection)
    return pole

def createAreaLight(
    name,
    pos=(0, 0, 0),
    rotation=(0, 0, 0),
    size=(1.0, 1.0),
    power=100.0,
    color=(1.0, 1.0, 1.0),
    collection=None,
):
    """Create an AREA light (a flat rectangular panel light -- good for
    grow-light strips / LED panels under a shelf tier, since it gives
    soft, even illumination rather than a single hard point source).
 
    Args:
        name: object name.
        pos: (x, y, z) world position.
        rotation: (x, y, z) Euler rotation in RADIANS. By default an area
            light shines along its local -Z axis, so to point it straight
            DOWN (e.g. mounted under a shelf, lighting the tier below)
            leave rotation at (0, 0, 0); to point it straight UP
            (e.g. lighting the underside of leaves) use (pi, 0, 0).
        size: (width, height) of the light panel in meters. Also accepts
            a single float for a square panel (handled below).
        power: light output in Watts. Area lights need much higher
            wattage than point/sun lights for comparable brightness,
            since the same energy is spread over the panel's whole area.
        color: (r, g, b) light color, each in 0-1.
        collection: a bpy collection to link the light into. If None,
            it's left in whatever collection Blender links new objects
            to by default (usually the active/scene collection).
 
    Returns:
        The created light OBJECT (not the light data-block -- use
        light_obj.data to reach light-specific settings like .shape,
        .size, .size_y, .energy, .color directly if you need to tweak
        them after creation).
    """
    light_data = bpy.data.lights.new(name=f"{name}_data", type="AREA")
 
    # size can be a single number (square) or an (width, height) pair
    if isinstance(size, (int, float)):
        width, height = size, size
    else:
        width, height = size
 
    light_data.shape = "RECTANGLE"
    light_data.size = width
    light_data.size_y = height
    light_data.energy = power
    light_data.color = color
 
    light_obj = bpy.data.objects.new(name=name, object_data=light_data)
    light_obj.location = pos
    light_obj.rotation_euler = rotation
 
    if collection is not None:
        collection.objects.link(light_obj)
    else:
        bpy.context.scene.collection.objects.link(light_obj)
 
    return light_obj

def relativToParent(child, parent, relativPos = None):
    if relativPos != None:
        child.location = (
            parent.location.x + relativPos[0],
            parent.location.y + relativPos[1],
            parent.location.z + relativPos[2],
        )
    # IMPORTANT: matrix_parent_inverse must be computed AFTER the location
    # above is set, using the parent's CURRENT world matrix. It "locks in"
    # the child's current world position at the moment of parenting, so
    # future movement of the parent still carries the child correctly.
    child.parent = parent
    child.matrix_parent_inverse = parent.matrix_world.inverted()

def joinCollectionObjects(collection, joined_name="Shelf"):
    """Join every object in `collection` into a single mesh object.
 
    bpy.ops.object.join() merges all currently SELECTED objects into the
    currently ACTIVE object, and deletes the others. So we need to:
      1. deselect everything else in the scene (join only cares about
         selection state, it doesn't know about our custom collection)
      2. select every object in our collection
      3. set one of them as the active object (it "survives" the join
         and keeps its name/origin -- the others merge into it)
      4. call join, then rename the survivor
    """
    objects = list(collection.objects)
    if not objects:
        return None
 
    bpy.ops.object.select_all(action="DESELECT")
 
    for obj in objects:
        obj.select_set(True)
 
    # The active object is the one whose origin/transform the merged
    # object inherits, so pick a sensible one (first story, here).
    bpy.context.view_layer.objects.active = objects[0]
 
    bpy.ops.object.join()
 
    joined_obj = bpy.context.view_layer.objects.active
    joined_obj.name = joined_name
    return joined_obj

def parentCollectionToFirst(collection, root_name=None):
    """Make every object in `collection` a child of the first object
    created in it (by default, whichever object is first in the
    collection's internal order -- for this script that's shelf_0).
 
    Unlike bpy.ops.object.join(), this keeps every pole and story as its
    own separate object -- they just become children of shelf_0, so
    moving/rotating/scaling shelf_0 carries the whole shelf with it,
    while each piece stays individually selectable and editable.
    """
    objects = list(collection.objects)
    if not objects:
        return None
 
    root = collection.objects[root_name] if root_name else objects[0]
 
    for obj in objects:
        if obj == root:
            continue
 
        # matrix_parent_inverse must be computed from the CURRENT world
        # matrices of parent and child, BEFORE reparenting, so the child
        # doesn't visually jump to a new position/rotation the moment
        # obj.parent is set. This is the general form of the same trick
        # used in relativToParent -- it works regardless of whether the
        # parent has rotation or non-uniform scale, which a plain
        # location-offset approach (like relativToParent) does not
        # handle correctly.
        obj.parent = root
        obj.matrix_parent_inverse = root.matrix_world.inverted()
    return root

def applyColorMaterial(obj, name, color=(0.5, 0.5, 0.5, 1.0), roughness=0.5):
    """Simplest case: flat/solid color, no texture image needed.
    Good for shelf frames, poles, pots -- anything that doesn't need
    surface detail.
    """
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is None:
        bsdf = mat.node_tree.nodes.new(type="ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = color
    bsdf.inputs["Roughness"].default_value = roughness
 
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    return mat

class Shelf:
    """A multi-story shelf with an area light above each story and four
    corner poles. All parts live in their own collection and are parented
    to the first story (self.root), so moving the root moves the whole shelf.
    """
    def __init__(self, name = "Shelf", shelfSpace = 0.8, nrStories = 3, shelfScale = (1,1,0.1),
                 position = (0,0,0), lightScale = None, lightPower = 50,
                 shelfColor = (1,1,1,1), poleColor = (0.7,0,0.7,1), poleRadius = 0.05):
        self.name = name
        self.shelfSpace = shelfSpace
        self.nrStories = nrStories
        self.shelfScale = shelfScale
        self.position = position
        self.lightScale = lightScale if lightScale is not None else shelfScale[:2]
        self.lightPower = lightPower
        self.shelfColor = shelfColor
        self.poleColor = poleColor
        self.poleRadius = poleRadius

        self.collection = createCollection(name)
        self.stories = []
        self.lights = []
        self.poles = []
        self.spots = []

        self._createStories()
        self._createPoles()
        self.root = parentCollectionToFirst(self.collection) # Makes it possible to move around the whole shelf

    def _createStories(self):
        for i in range(self.nrStories):
            shelfPos = (self.position[0],
                        self.position[1],
                        self.position[2] + (i+1)*self.shelfSpace)
            story = createShelfCompartment(
                pos= shelfPos,
                scale= self.shelfScale,
                name= f"{self.name}_story_{i}",
                collection= self.collection
            )
            applyColorMaterial(story, f"{self.name}_story_mat", color= self.shelfColor, roughness= 0.5)
            self.stories.append(story)

            lightPos = (story.location[0],
                        story.location[1],
                        story.location[2] - story.scale[2]/2 + self.shelfSpace)
            light = createAreaLight(
                name= f"{self.name}_light_{i}",
                pos= lightPos,
                size= self.lightScale,
                power= self.lightPower,
                collection= self.collection,
            )
            self.lights.append(light)

    def _createPoles(self):
        # Half the cylinder depth (createPole uses the default depth of 2)
        poleHeight = (self.stories[-1].location[2] - self.position[2] + self.shelfScale[2]) / 2
        for p in range(4):
            x = (self.shelfScale[0] / 2) * round(np.sin(p * pi / 2) + np.cos(p*pi / 2))
            y = (self.shelfScale[1] / 2) * round(np.sin(-p * pi / 2) + np.cos(-p*pi / 2))
            polePos = (self.position[0] + x, self.position[1] + y, self.position[2])
            pole = createPole(
                name= f"{self.name}_pole_{p}",
                pos= polePos,
                scale= (self.poleRadius, self.poleRadius, poleHeight),
                collection= self.collection
            )
            applyColorMaterial(pole, f"{self.name}_pole_mat", color= self.poleColor)
            self.poles.append(pole)

    @property
    def location(self):
        return self.root.location

    def moveTo(self, pos):
        self.root.location = pos
        return self

    def relativeMove(self, delta):
        self.root.location = tuple(l + d for l, d in zip(self.root.location, delta))
        return self

    def createSpots(self, nrSpots):
        """Evenly spaced world points on the top surface of each story,
        for placing plants/fruits on. Spots are laid out in a grid that
        follows the shelf's aspect ratio; a partly filled last row is centered.

        Returns (and saves in self.spots) a list per story of (x, y, z) tuples.
        Call again after moving the shelf -- the points are world positions.
        """
        sx, sy = self.shelfScale[0], self.shelfScale[1]
        # Pick the grid that balances square-ish cells against empty cells
        def gridScore(cols):
            rows = int(np.ceil(nrSpots / cols))
            return abs(np.log((sx/cols) / (sy/rows))) + (rows*cols - nrSpots) / nrSpots
        cols = min(range(1, nrSpots + 1), key=gridScore)
        rows = int(np.ceil(nrSpots / cols))

        # Local cube coords (cube spans -0.5..0.5), cell centers in each row
        local = []
        for r in range(rows):
            nrInRow = min(cols, nrSpots - r*cols)
            v = (r + 0.5) / rows - 0.5
            for c in range(nrInRow):
                u = (c + 0.5 + (cols - nrInRow)/2) / cols - 0.5
                local.append(Vector((u, v, 0.5)))  # z = 0.5 -> top surface

        bpy.context.view_layer.update()  # make sure matrix_world is current after moves
        self.spots = [[tuple(story.matrix_world @ p) for p in local] for story in self.stories]
        return self.spots
               




        





    
    




