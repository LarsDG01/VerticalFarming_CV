"""
Randomized indoor vertical-farm grow room for Blender (bpy).

Approach
--------
1. Parameters   GrowRoomParams describes one room (size, door, racks, lights,
                colours). A preset gives (min, max) ranges, or weights for
                choices, and GrowRoomGenerator.sample() draws a random room.
2. Shell        A 6 x 6 m insulated-panel room: floor, ceiling and walls with
                panel seams, metal floor joints, a cable tray along the
                ceiling and a cooling unit with pipes on the back wall.
3. Door         An opening in the front wall (-Y) with a frame. The door leaf
                is a separate object with its origin on the hinge, so it can
                be swung open (door_open, outwards).
4. Racks        Two rows of white slotted-upright shelving along the side
                walls, an aisle between them. Every tier is one connected
                slab with a grid of plant holes per section, and LED bars
                across the rack under the tier above. Optional circulation fans sit
                on the back end of each tier.
5. Lights       One area light under every tier's LED bars (they light the
                plants below), a soft ceiling fill and a dim world, so the
                white room looks evenly lit like a real grow room.

The room's floor centre is the origin, +Y points from the door to the back
wall. GrowRoom.spots[rack][tier] holds the plant hole centres on top of the
slabs in world coordinates: plants placed there stand in the holes.

Run from Blender's Text Editor (Alt+P) or:  blender --python greenhouse.py
"""
import sys
import os
# Fixing script finding due to blender PY module issues
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.append(script_dir)
import math
import random
from dataclasses import asdict, dataclass, fields

import bpy # pyright: ignore[reportMissingModuleSource]
from mathutils import Vector # pyright: ignore[reportMissingModuleSource]


# --------------------------------------------------------------------------
# Parameters
# --------------------------------------------------------------------------

@dataclass
class GrowRoomParams:
    # Room (metres, inside dimensions)
    width: float = 6.0              # along X
    length: float = 6.0             # along Y, door at -Y
    height: float = 2.8
    wall_thickness: float = 0.1
    panel_width: float = 1.2        # insulated panel width, seam spacing

    # Door
    door_width: float = 0.9
    door_height: float = 2.05
    door_x: float = 0.0             # centre of the door, kept inside the aisle
    door_open: float = 0.0          # swing angle, radians (outwards)

    # Racks: one row along each side wall
    rack_depth: float = 1.1         # across the rack (X)
    wall_gap: float = 1.0           # side wall -> back of the rack
    front_clear: float = 1.0        # door wall -> start of the racks
    back_gap: float = 1.0           # end of the racks -> back wall
    sections: int = 2               # bays along the rack, uprights between them
    tiers: int = 2                  # stories
    first_tier: float = 0.3         # height of the lowest slab
    rack_height: float = 2.4
    upright: float = 0.04           # upright tube size

    # Slab on every story, with plant holes per section
    holes_along: int = 4            # along the rack (Y)
    holes_across: int = 3           # across the rack (X)
    hole_radius: float = 0.04
    slab_thickness: float = 0.04

    # Lights and fans
    led_spacing: float = 0.12       # LED bar pitch along the rack
    led_color: str = "white"        # see LED_COLORS
    led_power: float = 400.0        # W per tier (area light)
    led_strength: float = 8.0       # emission of the visible LED strips
    room_fill: float = 200.0        # W, ceiling fill light
    ambient: float = 0.25           # world strength
    fan_chance: float = 0.7         # chance of a fan on each tier's back end

    # Colours (display value 0..1: light grey panels, dark grey floor)
    wall_value: float = 0.62
    floor_value: float = 0.32
    frame_value: float = 0.88
    floor_roughness: float = 0.3

    seed: int = 0


LED_COLORS = {
    "white": (1.0, 1.0, 1.0),
    "warm":  (1.0, 0.92, 0.82),
    "pink":  (1.0, 0.72, 0.9),      # red/blue grow light mix
}

# Presets: (min, max) is sampled uniformly, {option: weight} is a weighted
# choice, and a plain value is used as-is.
ROOM_TYPES = {
    "vertical_farm": dict(
        width=6.0, length=6.0, height=(2.7, 3.0),
        door_x=(-0.3, 0.3),
        rack_depth=(0.95, 1.2), wall_gap=1.0, front_clear=1.0, back_gap=1.0,
        sections=2, tiers=2, first_tier=(0.25, 0.35), rack_height=(2.35, 2.5),   # >= 0.85 m per story
        holes_along=4, holes_across=3,
        led_spacing=(0.1, 0.15), led_color={"white": 3, "warm": 1, "pink": 1},
        led_power=(300.0, 600.0), led_strength=(5.0, 12.0), room_fill=(120.0, 350.0),
        ambient=(0.15, 0.35), fan_chance=0.7,
        wall_value=(0.55, 0.68), floor_value=(0.25, 0.38), frame_value=(0.82, 0.92),
        floor_roughness=(0.2, 0.4),
    ),
}


# --------------------------------------------------------------------------
# Generator
# --------------------------------------------------------------------------

class GrowRoom:
    """A generated room: its objects, lights and the plant spots on the racks."""

    def __init__(self, params: GrowRoomParams, collection):
        self.params = params
        self.collection = collection
        self.objects = []
        self.lights = []
        self.door = None
        self.mats = {}
        self.spots = []             # spots[rack][tier] -> [Vector, ...]
        self.blocks = []            # (min, max) world boxes of rack parts plants could reach:
                                    # uprights and circulation fans

    def all_spots(self, tier=None):
        """Every plant hole, optionally only of one tier."""
        return [s for rack in self.spots for k, holes in enumerate(rack)
                if tier is None or k == tier for s in holes]

    def add_net_pots(self, spots, name="NetPots"):
        """A net pot with a growing plug in each of these holes. Returns where
        the plants go: the plug tops, a bit lower so the stem base is buried."""
        m = self.mats
        r = self.params.hole_radius
        mesh = _Mesh()
        bases = []
        h = 0.0045                                                                         # plug top, just above the rim
        for s in spots:
            mesh.cylinder((s.x, s.y, s.z - 0.035), r - 0.002, 0.07, m["pot"], sides=24)     # basket in the hole
            mesh.cylinder((s.x, s.y, s.z + 0.002), r + 0.012, 0.004, m["pot"], sides=24)    # rim on the slab
            mesh.cylinder((s.x, s.y, s.z + (h - 0.05) / 2), r - 0.006, h + 0.05, m["plug"], sides=20)
            bases.append(Vector((s.x, s.y, s.z + h - 0.008)))
        self.objects.append(mesh.build(name, self.collection))
        return bases


class GrowRoomGenerator:
    """Samples random GrowRoomParams and builds rooms."""

    def __init__(self, preset="vertical_farm", seed=None, overrides=None):
        if isinstance(preset, str):
            preset = ROOM_TYPES[preset]
        self.ranges = {**preset, **(overrides or {})}
        self.seed = seed if seed is not None else random.randrange(2 ** 31)
        self.rng = random.Random(self.seed)

    def _draw(self, f, v):
        if isinstance(v, dict):
            options, weights = zip(*v.items())
            return self.rng.choices(options, weights=weights)[0]
        if isinstance(v, tuple) and f.type is not tuple:
            lo, hi = v
            return self.rng.randint(int(lo), int(hi)) if f.type is int else self.rng.uniform(lo, hi)
        return v

    def sample(self, **overrides):
        """Draw one random GrowRoomParams. Keyword overrides beat the preset."""
        ranges = {**self.ranges, **overrides}
        kw = {f.name: self._draw(f, ranges[f.name]) for f in fields(GrowRoomParams)
              if f.name in ranges and f.name != "seed"}
        kw["seed"] = self.rng.randrange(2 ** 31)
        return GrowRoomParams(**kw)

    def create_random(self, name="GrowRoom", collection=None, **overrides):
        return self.create(self.sample(**overrides), name, collection)

    def create(self, p: GrowRoomParams, name="GrowRoom", collection=None):
        """Build the room into collection (default: a new one called name)."""
        if collection is None:
            collection = bpy.data.collections.new(name)
            bpy.context.scene.collection.children.link(collection)
        room = GrowRoom(p, collection)
        mats = room.mats = build_materials(p, name)

        room.objects.append(build_shell(p, mats, f"{name}_shell", collection))
        room.door = build_door_leaf(p, mats, f"{name}_door", collection)
        room.objects.append(room.door)
        for r, (cx, cy, ly) in enumerate(rack_layout(p)):
            rack, spots, lights, blocks = build_rack(p, mats, cx, cy, ly, f"{name}_rack_{r}", collection)
            room.objects.append(rack)
            room.spots.append(spots)
            room.lights += lights
            room.blocks += blocks
        # soft fill from the ceiling, and its bounce off the white floor and racks up to the ceiling
        size = (p.width * 0.8, p.length * 0.8)
        room.lights.append(_area_light(f"{name}_fill", (0.0, 0.0, p.height - 0.02), size,
                                       p.room_fill, (1.0, 1.0, 1.0), collection))
        room.lights.append(_area_light(f"{name}_bounce", (0.0, 0.0, p.rack_height + 0.05), size,
                                       0.6 * p.room_fill, (1.0, 1.0, 1.0), collection, up=True))
        set_world(p.ambient)
        collection["grow_room"] = asdict(p)
        return room


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------

# Box faces over the corners v(i) = (x[i & 1], y[i >> 1 & 1], z[i >> 2 & 1]), outward normals
_BOX_FACES = ((0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5))


class _Mesh:
    """Collects boxes and cylinders into one mesh, a material slot per material."""

    def __init__(self):
        self.verts, self.faces, self.face_mats = [], [], []
        self.mats, self.slots = [], {}

    def _slot(self, mat):
        if mat.name not in self.slots:
            self.slots[mat.name] = len(self.mats)
            self.mats.append(mat)
        return self.slots[mat.name]

    def box(self, a, b, mat):
        """Axis-aligned box between the corners a and b."""
        x, y, z = (sorted(c) for c in zip(a, b))
        base = len(self.verts)
        self.verts += [(x[i & 1], y[i >> 1 & 1], z[i >> 2 & 1]) for i in range(8)]
        slot = self._slot(mat)
        for f in _BOX_FACES:
            self.faces.append(tuple(base + i for i in f))
            self.face_mats.append(slot)

    def cylinder(self, centre, radius, depth, mat, axis="Z", sides=16):
        """Closed cylinder around centre, its axis along X, Y or Z."""
        # (a, b, c) with c along the axis -> world, cyclic so the normals stay outward
        order = {"X": (2, 0, 1), "Y": (1, 2, 0), "Z": (0, 1, 2)}[axis]
        base = len(self.verts)
        for c in (-depth / 2, depth / 2):
            for k in range(sides):
                t = 2 * math.pi * k / sides
                abc = (radius * math.cos(t), radius * math.sin(t), c)
                self.verts.append(tuple(centre[i] + abc[order[i]] for i in range(3)))
        slot = self._slot(mat)
        for k in range(sides):
            k1 = (k + 1) % sides
            self.faces.append((base + k, base + k1, base + sides + k1, base + sides + k))
        self.faces.append(tuple(base + sides + k for k in range(sides)))
        self.faces.append(tuple(base + k for k in reversed(range(sides))))
        self.face_mats += [slot] * (sides + 2)

    def _face(self, verts, mat):
        base = len(self.verts)
        self.verts += verts
        self.faces.append(tuple(range(base, base + len(verts))))
        self.face_mats.append(self._slot(mat))

    def holed_slab(self, x0, x1, y0, y1, z0, z1, nx, ny, radius, mat, sides=16):
        """Slab with an nx * ny grid of round holes through it, one per cell.
        Returns the hole centres on the top face."""
        hx, hy = (x1 - x0) / nx / 2, (y1 - y0) / ny / 2
        ring = []               # (circle, cell border) offsets, corners at k = sides / 8 * (1, 3, 5, 7)
        for k in range(sides):
            t = 2 * math.pi * k / sides
            c, s = math.cos(t), math.sin(t)
            sq = 1.0 / max(abs(c), abs(s))
            ring.append(((radius * c, radius * s), (hx * c * sq, hy * s * sq)))
        slot = self._slot(mat)
        centres = []
        for i in range(nx):
            for j in range(ny):
                cx, cy = x0 + (2 * i + 1) * hx, y0 + (2 * j + 1) * hy
                base = len(self.verts)
                for z in (z1, z0):
                    for (ax, ay), (bx, by) in ring:
                        self.verts += [(cx + ax, cy + ay, z), (cx + bx, cy + by, z)]
                top, bot = base, base + 2 * sides       # even index circle, odd border
                for k in range(sides):
                    a, b = 2 * k, 2 * ((k + 1) % sides)
                    self.faces.append((top + a + 1, top + b + 1, top + b, top + a))   # top
                    self.faces.append((bot + a, bot + b, bot + b + 1, bot + a + 1))   # bottom
                    self.faces.append((top + a, top + b, bot + b, bot + a))           # hole wall
                self.face_mats += [slot] * (3 * sides)
                centres.append(Vector((cx, cy, z1)))
        # outer edges
        self._face([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], mat)
        self._face([(x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1)], mat)
        self._face([(x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1)], mat)
        self._face([(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)], mat)
        return centres

    def build(self, name, collection):
        me = bpy.data.meshes.new(name)
        me.from_pydata(self.verts, [], self.faces)
        for m in self.mats:
            me.materials.append(m)
        me.polygons.foreach_set("material_index", self.face_mats)
        me.update()
        obj = bpy.data.objects.new(name, me)
        collection.objects.link(obj)
        return obj


def rack_layout(p: GrowRoomParams):
    """(centre x, centre y, length) of the two rack rows."""
    y0 = -p.length / 2 + p.front_clear
    y1 = p.length / 2 - p.back_gap
    cx = p.width / 2 - p.wall_gap - p.rack_depth / 2
    return [(-cx, (y0 + y1) / 2, y1 - y0), (cx, (y0 + y1) / 2, y1 - y0)]


def rack_levels(p: GrowRoomParams):
    """Heights of the slab under every tier, and of the top frame last."""
    spacing = (p.rack_height - p.first_tier) / p.tiers
    return [p.first_tier + k * spacing for k in range(p.tiers)] + [p.rack_height]


def door_centre(p: GrowRoomParams):
    """door_x, kept inside the aisle between the racks."""
    aisle = p.width / 2 - p.wall_gap - p.rack_depth
    room = max(aisle - p.door_width / 2 - 0.08, 0.0)
    return min(max(p.door_x, -room), room)


def build_shell(p: GrowRoomParams, m, name, collection):
    """Floor, ceiling, walls with the door opening and frame, and the fixtures."""
    W, L, H, t = p.width / 2, p.length / 2, p.height, p.wall_thickness
    mesh = _Mesh()
    mesh.box((-W - t, -L - t, -0.05), (W + t, L + t, 0.0), m["floor"])
    mesh.box((-W - t, -L - t, H), (W + t, L + t, H + 0.05), m["wall"])
    mesh.box((-W - t, -L, 0), (-W, L, H), m["wall"])                    # left
    mesh.box((W, -L, 0), (W + t, L, H), m["wall"])                      # right
    mesh.box((-W - t, L, 0), (W + t, L + t, H), m["wall"])              # back

    # front wall around the door opening, and the frame in it
    dx, fw = door_centre(p), 0.06
    hx0, hx1 = dx - p.door_width / 2 - fw, dx + p.door_width / 2 + fw
    top = p.door_height + fw
    mesh.box((-W - t, -L - t, 0), (hx0, -L, H), m["wall"])
    mesh.box((hx1, -L - t, 0), (W + t, -L, H), m["wall"])
    mesh.box((hx0, -L - t, top), (hx1, -L, H), m["wall"])
    yf = (-L - t - 0.01, -L + 0.01)
    mesh.box((hx0, yf[0], 0), (hx0 + fw, yf[1], top), m["door_frame"])
    mesh.box((hx1 - fw, yf[0], 0), (hx1, yf[1], top), m["door_frame"])
    mesh.box((hx0, yf[0], p.door_height), (hx1, yf[1], top), m["door_frame"])

    # panel seams on the walls and the ceiling
    s, e = 0.003, 0.002
    for k in range(1, int(p.length / p.panel_width) + 1):
        y = -L + k * p.panel_width
        if y < L - 0.05:
            mesh.box((-W, y - s, 0), (-W + e, y + s, H), m["seam"])
            mesh.box((W - e, y - s, 0), (W, y + s, H), m["seam"])
            mesh.box((-W, y - s, H - e), (W, y + s, H), m["seam"])
    for k in range(1, int(p.width / p.panel_width) + 1):
        x = -W + k * p.panel_width
        if x < W - 0.05:
            mesh.box((x - s, L - e, 0), (x + s, L, H), m["seam"])
            if not hx0 - 0.05 < x < hx1 + 0.05:
                mesh.box((x - s, -L, 0), (x + s, -L + e, H), m["seam"])

    # metal joints across the floor
    for f in (1 / 3, 2 / 3):
        y = -L + f * p.length
        mesh.box((-W, y - 0.02, 0), (W, y + 0.02, 0.002), m["metal"])

    # cable tray along the ceiling
    mesh.box((-0.1, -L, H - 0.08), (0.1, L, H - 0.065), m["fixture"])
    for k in range(5):
        y = -L + (k + 0.5) * p.length / 5
        mesh.box((-0.005, y - 0.005, H - 0.065), (0.005, y + 0.005, H), m["fixture"])

    # cooling unit on the back wall, above the aisle, with its pipes
    z0, z1 = H - 0.6, H - 0.3
    mesh.box((-0.45, L - 0.25, z0), (0.45, L, z1), m["fixture"])
    mesh.box((-0.4, L - 0.252, z0 + 0.03), (0.4, L - 0.25, z0 + 0.1), m["dark"])
    for x in (-0.6, -0.52):
        mesh.cylinder((x, L - 0.04, (z0 + H) / 2), 0.015, H - z0, m["pipe"])
    mesh.cylinder((-0.51, L - 0.04, z0 + 0.15), 0.015, 0.1, m["pipe"], axis="X")
    return mesh.build(name, collection)


def build_door_leaf(p: GrowRoomParams, m, name, collection):
    """Door leaf with its origin on the hinge, handles on both sides."""
    w, h, d = p.door_width, p.door_height - 0.01, 0.06
    mesh = _Mesh()
    mesh.box((0, -d / 2, 0), (w, d / 2, h), m["door"])
    for side in (1, -1):        # +1 room side, -1 outside
        y0 = side * d / 2
        mesh.box((w - 0.1, y0, 1.0), (w - 0.07, y0 + side * 0.05, 1.03), m["metal"])
        mesh.box((w - 0.24, y0 + side * 0.04, 1.0), (w - 0.07, y0 + side * 0.055, 1.03), m["metal"])
    mesh.box((0.02, d / 2, 0.02), (w - 0.02, d / 2 + 0.003, 0.3), m["metal"])     # kick plate
    door = mesh.build(name, collection)
    door.location = (door_centre(p) - w / 2, -p.length / 2 - p.wall_thickness / 2, 0.005)
    door.rotation_euler.z = -p.door_open
    return door


def build_rack(p: GrowRoomParams, m, cx, cy, ly, name, collection):
    """One shelving row centred at (cx, cy), depth along X and length ly
    along Y. Returns (object, spots per tier, area lights, upright and fan boxes)."""
    rng = random.Random(p.seed + int(1000 * cx))
    mesh = _Mesh()
    dx, u = p.rack_depth, p.upright
    x0, x1 = cx - dx / 2, cx + dx / 2
    y0, y1 = cy - ly / 2, cy + ly / 2
    bays = max(1, p.sections)
    ys = [y0 + u / 2 + (ly - u) * i / bays for i in range(bays + 1)]
    xs = (x0 + u / 2, x1 - u / 2)

    # slotted uprights
    uprights = []
    slot_w, slot_h, pitch = 0.008, 0.025, 0.05
    for x in xs:
        for y in ys:
            mesh.box((x - u / 2, y - u / 2, 0), (x + u / 2, y + u / 2, p.rack_height), m["frame"])
            uprights.append((Vector((x - u, y - u, 0)), Vector((x + u, y + u, p.rack_height))))
            mesh.box((x - u, y - u, 0), (x + u, y + u, 0.006), m["frame"])           # foot plate
            z = 0.05
            while z + slot_h < p.rack_height - 0.03:
                for sx in (-1, 1):
                    xf = x + sx * u / 2
                    mesh.box((xf, y - slot_w / 2, z), (xf + sx * 0.001, y + slot_w / 2, z + slot_h), m["dark"])
                    yf = y + sx * u / 2
                    mesh.box((x - slot_w / 2, yf, z), (x + slot_w / 2, yf + sx * 0.001, z + slot_h), m["dark"])
                z += pitch

    # levels: a slab per tier, the top frame above the last one
    levels = rack_levels(p)
    bh, bw = 0.05, 0.03
    for z in levels:
        for x in xs:            # beams along the rack
            mesh.box((x - bw / 2, y0, z - bh), (x + bw / 2, y1, z), m["frame"])
        for y in ys:            # cross beams
            mesh.box((x0, y - bw / 2, z - bh), (x1, y + bw / 2, z), m["frame"])

    spots, lights, blocks = [], [], uprights
    color = LED_COLORS[p.led_color]
    for k, z in enumerate(levels[:-1]):
        # one connected slab over the whole rack, holes_along * holes_across per section
        spots.append(mesh.holed_slab(x0, x1, y0, y1, z, z + p.slab_thickness, p.holes_across,
                                     bays * p.holes_along, p.hole_radius, m["slab"]))

        # LED bars across the rack, hanging under the next level
        led_z = levels[k + 1] - bh
        for rx in (cx - 0.3 * dx, cx + 0.3 * dx):
            mesh.box((rx - 0.02, y0, led_z - 0.03), (rx + 0.02, y1, led_z), m["led_housing"])
        n_led = max(1, int((ly - 0.1) / p.led_spacing))
        for i in range(n_led):
            y = (y0 + y1) / 2 + (i - (n_led - 1) / 2) * p.led_spacing
            bz = led_z - 0.03
            mesh.box((x0 + 0.05, y - 0.0125, bz - 0.012), (x1 - 0.05, y + 0.0125, bz), m["led_housing"])
            mesh.box((x0 + 0.06, y - 0.006, bz - 0.016), (x1 - 0.06, y + 0.006, bz - 0.012), m["led"])
        lights.append(_area_light(f"{name}_light_{k}", (cx, cy, led_z - 0.05), (dx * 0.9, ly * 0.95),
                                  p.led_power, color, collection))

        # circulation fan on the back end, blowing along the rack
        if rng.random() < p.fan_chance:
            fz = led_z - 0.22
            mesh.cylinder((cx, y1 - 0.05, fz), 0.13, 0.06, m["fan"], axis="Y", sides=24)
            mesh.cylinder((cx, y1 - 0.05, fz), 0.04, 0.07, m["dark"], axis="Y", sides=16)
            mesh.box((cx - 0.15, y1 - 0.06, fz - 0.15), (cx + 0.15, y1 - 0.04, fz - 0.13), m["fan"])
            blocks.append((Vector((cx - 0.15, y1 - 0.085, fz - 0.15)), Vector((cx + 0.15, y1 - 0.015, fz + 0.13))))

    return mesh.build(name, collection), spots, lights, blocks


# --------------------------------------------------------------------------
# Materials and lights
# --------------------------------------------------------------------------

def _material(name, value, roughness=0.5, metallic=0.0, color=None, emission=0.0):
    """Principled material, grey of a display value or a linear colour."""
    mat = bpy.data.materials.new(name)
    if mat.node_tree is None:               # Blender < 5
        mat.use_nodes = True
    bsdf = next(n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    rgba = (*color, 1.0) if color else (value ** 2.2,) * 3 + (1.0,)
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if emission > 0:
        for em in ("Emission Color", "Emission"):       # 4.x+ / 3.x
            if em in bsdf.inputs:
                bsdf.inputs[em].default_value = rgba
                break
        bsdf.inputs["Emission Strength"].default_value = emission
    mat.diffuse_color = rgba
    return mat


def build_materials(p: GrowRoomParams, name="GrowRoom"):
    led = LED_COLORS[p.led_color]
    return {
        "wall":        _material(f"{name}_wall", p.wall_value, 0.5),
        "floor":       _material(f"{name}_floor", p.floor_value, p.floor_roughness),
        "seam":        _material(f"{name}_seam", p.wall_value * 0.6, 0.6),
        "door":        _material(f"{name}_door", p.wall_value * 0.95, 0.45),
        "door_frame":  _material(f"{name}_door_frame", 0.6, 0.4, 0.5),
        "metal":       _material(f"{name}_metal", 0.7, 0.3, 1.0),
        "fixture":     _material(f"{name}_fixture", 0.9, 0.4),
        "dark":        _material(f"{name}_dark", 0.08, 0.6),
        "pipe":        _material(f"{name}_pipe", 0.05, 0.5),
        "frame":       _material(f"{name}_frame", p.frame_value, 0.35),
        "slab":        _material(f"{name}_slab", 0.92, 0.3),
        "pot":         _material(f"{name}_pot", 0.05, 0.5),
        "plug":        _material(f"{name}_plug", 0.02, 0.9),
        "led_housing": _material(f"{name}_led_housing", 0.35, 0.4, 0.6),
        "led":         _material(f"{name}_led", 1.0, 0.3, color=led, emission=p.led_strength),
        "fan":         _material(f"{name}_fan", 0.06, 0.5),
    }


def _area_light(name, location, size, power, color, collection, up=False):
    """Rectangular area light shining down (-Z), or up."""
    data = bpy.data.lights.new(name, 'AREA')
    data.shape = 'RECTANGLE'
    data.size, data.size_y = size
    data.energy = power
    data.color = color
    obj = bpy.data.objects.new(name, data)
    obj.location = location
    if up:
        obj.rotation_euler.x = math.pi
    collection.objects.link(obj)
    return obj


def set_world(strength, color=(0.8, 0.8, 0.82)):
    scene = bpy.context.scene
    world = scene.world or bpy.data.worlds.new("World")
    scene.world = world
    if world.node_tree is None:
        world.use_nodes = True
    bg = next(n for n in world.node_tree.nodes if n.type == 'BACKGROUND')
    bg.inputs["Color"].default_value = (*color, 1.0)
    bg.inputs["Strength"].default_value = strength


# --------------------------------------------------------------------------
# Test render
# --------------------------------------------------------------------------

def render_test(seed=None, filepath=None, resolution=(1200, 900), engine=None):
    """Build a random room and render it from the door looking in and from
    the back looking at the door. Returns (room, filepaths)."""
    filepath = filepath or os.path.join(script_dir, "renders", "grow_room_{}.png")
    gen = GrowRoomGenerator(seed=seed)
    room = gen.create_random()
    p = room.params

    scene = bpy.context.scene
    cam = bpy.data.objects.new("GrowRoom_cam", bpy.data.cameras.new("GrowRoom_cam"))
    cam.data.lens = 16
    cam.data.clip_start = 0.01
    room.collection.objects.link(cam)
    scene.camera = cam
    engines = bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items.keys()
    scene.render.engine = engine or next(e for e in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE", "CYCLES")
                                         if e in engines)
    if hasattr(scene.eevee, "use_gtao"):
        scene.eevee.use_gtao = True
    scene.render.resolution_x, scene.render.resolution_y = resolution
    scene.render.resolution_percentage = 100

    dx = door_centre(p)
    views = {
        "from_door": ((dx, -p.length / 2 + 0.25, 1.5), (dx, p.length / 2, 1.1)),
        "to_door":   ((0.0, p.length / 2 - 0.3, 1.7), (dx, -p.length / 2, 1.0)),
    }
    paths = []
    for view, (pos, target) in views.items():
        cam.location = pos
        cam.rotation_euler = (Vector(target) - Vector(pos)).to_track_quat('-Z', 'Y').to_euler()
        scene.render.filepath = filepath.format(view)
        bpy.ops.render.render(write_still=True)
        paths.append(scene.render.filepath)
    print(f"Rendered grow room (seed {gen.seed}): {len(room.all_spots())} plant spots, "
          f"{p.tiers} tiers, LEDs {p.led_color}")
    for path in paths:
        print(f"  {path}")
    return room, paths



if __name__ == "__main__":         # only when run directly, not when main.py imports it
    from scene_reset import full_reset
    full_reset()
    render_test()
