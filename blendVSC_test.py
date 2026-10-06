import bpy # pyright: ignore[reportMissingModuleSource]
#from scene_reset import full_reset
import numpy as np
from scene_reset import full_reset
pi = np.pi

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

def unLink(obj, collection = None):
    for objI in collection.objects:
        if objI.name == obj.name:
            collection.objects.unlink(obj)

def createShelfCompartment(pos,scale,name,collection = None):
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
    bsdf.inputs["Base Color"].default_value = color
    bsdf.inputs["Roughness"].default_value = roughness
 
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    return mat

def createShelf(shelfName = "Shelf", shelfSpace = 0.8, nrStories = 3, shelfScale= (1,1,0.1),
                position= (0,0,0.0), lightScale= None, lightPower= 50, shelfColor = (1,1,1,1)
                ):
   
    Shelf = createCollection(shelfName)
    if lightScale == None:
        lightScale = shelfScale[:2]
        
    for i in range(nrStories):
        shelfPos = (position[0], position[1], position[2] + (i+1)*shelfSpace)
        storie = createShelfCompartment(
            pos= shelfPos,
            scale= shelfScale,
            name = f"shelf_{i}",
            collection= Shelf
        )
        applyColorMaterial(storie, "blue", color= shelfColor, roughness= 0.5)
        
        lightPos = (storie.location[0], 
                    storie.location[1],
                    storie.location[2] - storie.scale[2]/2 + shelfSpace
                    )
        
        light = createAreaLight(
            name= f"light_{i}",
            pos= lightPos,
            size= shelfScale[:2],
            power= lightPower,
            collection= Shelf,        
        )
        

    poleHeight = (Shelf.objects[f"shelf_{nrStories-1}"].location[2] + shelfScale[2])/2
    for p in range(4):
        x = (shelfScale[0] / 2) * round(np.sin(p * pi / 2) + np.cos(p*pi / 2))
        y = (shelfScale[1] / 2) * round(np.sin(-p * pi / 2) + np.cos(-p*pi / 2))
        polePos = (x,y, 0)
        pole = createPole(
            name = f"pole_{p}",
            pos= polePos,
            scale= (0.05, 0.05, poleHeight), 
            collection= Shelf
        )
        applyColorMaterial(pole, name= "something", color=(0.7, 0, 0.7, 0))

        
    parent = parentCollectionToFirst(Shelf) # Makes it possible to move around the whole shelf
    return Shelf, parent
               

full_reset(keep_camera= True)      

shelf_1, parentShelf = createShelf(
    shelfSpace= 1.0,
    nrStories= 3,
    shelfScale= (1, 2, 0.2),
    position= (0, 0, 0),
    shelfColor= (0,0,0.8, 1)
)




        





    
    




