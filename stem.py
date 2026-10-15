import sys
import os
# Fixing script finding due to blender PY module issues
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.append(script_dir)
import bpy
from mathutils import Vector, Matrix
import numpy as np


""" 
Stem Generation:
- Used for general stem generation, can be used for the main stem,
  and offshoots (forgreninger) at nodes. 
- TODO:
    - Geometry: should be a rounded ish square, with some winding
    - Contain node pts at some regular intervals
        - single nodes: offshoots with one child stem
        - Split nodes: where the node ends and generates multiple children
          in all directions
        - Directions: Nodes generaly point upwards and spread around the Z-axis
            - Offshoots tend to grow upwards, even if the node points down
        - More nodes higher on the main stem
    - Coloring: green-darkgreen-brown gradients
    
limits:
    - Limit the max winding possible
    - Size limiting for stem
    - Node seperation
    - Node direction limits
    - 
"""

class Bounds:
    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z

class StemParams:
    origin: float= [0,0,0] # start pt xyz
    length: float= 1.0 # [m]
    step_size: float= 0.0035 # [m] 3,5mm
    step_length: float= length/step_size
    direction= Vector.normalize([0, 0, 1]) # xyz, normalized direction
    bounds: Bounds
    k0: float= 0 # Start curvature of stem
    k_typ: float= 1.5 # typical curvature, how strong it bends[rad/m]
    k_memory: float= 0.2 # low -> sweeping arcs, high -> wiggly
    k_max: float= 8.0 # limiting sharp turns
    tropism_target: float= [0,0,0.8] # a pt to grow towards
    tropism_strength: float= 3 # speed towards target, depend on time?
    clearance: float= 0.05 # clearance from other stems

#-----------------------------------------------------------------

class Stem:
    def __init__(self, params: StemParams):
        self.params = params
        pass
    
    def center_line(self): # creates a set of pts for the stem curvature/shape
        curP = self.params.origin
        params = self.params
        
        step_size = params.step_size
        dir = params.direction
        s_dir = Vector.orthogonal(dir)
        b_dir = Vector.cross(dir, s_dir)
        k_typ = params.k_typ
        k_mem = params.k_memory
        k0 = params.k0
        noise_strength = k_typ*np.sqrt(2/k_mem)
        pts = []
        directions = []
        s_dirs = []
        
        
        
        
        
        
    