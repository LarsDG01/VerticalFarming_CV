import sys
import os
# Fixing script finding due to blender PY module issues
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.append(script_dir)
import colorsys
import math
import random
from dataclasses import asdict, dataclass, field, fields

import bpy # type: ignore
from mathutils import Vector, noise
from mathutils.kdtree import KDTree


"""
Stem Generation:
- Used for general stem generation, can be used for the main stem,
  and offshoots (forgreninger) at nodes.

Approach
--------
1. Parameters   StemParams describes one stem. STEM_TYPES gives (min, max)
                ranges for a "main" stem and an "offshoot"; StemGenerator
                samples them, like PepperGenerator does for peppers.
2. Center line  Grown step by step (step_size). The curvature is a random
                walk (Ornstein-Uhlenbeck) in the plane across the stem, so it
                bends in smooth arcs; k_max limits sharp turns. Tropism pulls
                it towards a direction/target, clearance pushes it away from
                stems that already exist.
3. Splitting    Every step has a chance to end the stem in a split node. The
                chance (hazard) grows with t = s / length, so the longer the
                stem gets the more likely it is to fork.
4. Nodes        Placed along the stem at random intervals that shrink towards
                the top (more nodes higher up), rotated around the stem by
                the golden angle and tilted upwards.
                    single: offshoot with one child stem
                    split:  the stem ends and forks into 2-3 children
                    tip:    terminal bud, no children
5. Children     StemGenerator grows a child stem for each node direction, with
                the "offshoot" preset, recursively down to max_depth.
6. Geometry     Rounded-square cross-section (superellipse) swept along the
                center line, tapering and slowly winding.
7. Material     Vertex attribute stem_wood (1 old/woody -> 0 young) drives a
                brown -> dark green -> green gradient; stem_streak (angle
                around, length along) draws purple-brown streaks along the stem.

All stems of a plant are built in plant-local coordinates and parented to the
main stem object, so moving the main stem moves the whole plant.
"""


# --------------------------------------------------------------------------
# Parameters
# --------------------------------------------------------------------------

ENV_START = 0.03                # m from a stem's start before it avoids the room / other plants


@dataclass
class Bounds:
    """Axis-aligned box the stems must stay inside, (min, max) per axis."""
    x: tuple = (-math.inf, math.inf)
    y: tuple = (-math.inf, math.inf)
    z: tuple = (-math.inf, math.inf)

    def contains(self, p):
        return all(lo <= c <= hi for c, (lo, hi) in zip(p, (self.x, self.y, self.z)))


@dataclass
class StemParams:
    # Growth (lengths in metres)
    origin: tuple = (0.0, 0.0, 0.0)     # start pt xyz
    direction: tuple = (0.0, 0.0, 1.0)  # start direction, normalized when used
    length: float = 0.7                 # target length, shorter if it splits
    step_size: float = 0.0035           # 3.5 mm

    # Curvature, a random walk across the stem [rad/m]
    k0: float = 0.0                     # start curvature
    k_typ: float = 1.5                  # typical curvature, how strong it bends
    k_memory: float = 0.2               # correlation length [m]: low -> wiggly, high -> sweeping arcs
    k_max: float = 8.0                  # limiting sharp turns

    # Steering
    tropism: tuple = (0.0, 0.0, 1.0)    # direction to grow towards
    tropism_target: tuple = None        # a pt to grow towards, overrides tropism
    tropism_strength: float = 3.0       # how fast it turns towards it [rad/m]
    clearance: float = 0.05             # clearance from other stems
    avoid_strength: float = 15.0
    bounds: Bounds = None               # stop growing outside these

    # Shape
    radius: float = 0.01                # base radius
    taper: float = 0.4                  # tip radius = radius * (1 - taper)
    squareness: float = 5.0             # 2 round -> higher more square
    winding: float = 0.0                # twist of the cross-section [rad/m]
    profile_points: int = 16
    flare: float = 0.0                  # extra base radius, fraction of radius (blends into the parent)
    flare_length: float = 0.01          # how fast the flare fades [m]
    flare_hold: float = 0.0             # full flare kept up to here, then it fades [m]
    base_scale: float = 1.0             # radius factor at s = 0, rising to 1 at flare_hold (stays inside the parent)
    node_swell: float = 0.15            # bulge at the nodes, fraction of radius
    tip_swell: float = 1.6              # a stem that doesn't fork ends in a rounded knob this many
    tip_min_radius: float = 0.0025      # times its tip radius (at least this) [m], which holds
                                        # the bases of the tip leaves

    # Imperfections
    node_kink: float = 0.12             # zigzag: bends away from each side shoot [rad]
    radius_noise: float = 0.08          # slow thickness variation along the stem, fraction
    profile_noise: float = 0.06         # irregular, slowly changing cross-section, fraction
    lump: float = 0.05                  # small surface lumps, fraction of radius
    lump_scale: float = 250.0           # lump frequency [1/m]
    noise_scale: float = 25.0           # frequency of the slow variations along the stem [1/m]

    # Emergence: the stem starts along emerge_from and bends into direction
    emerge_from: tuple = None
    emerge_length: float = 0.0
    profile_normal: tuple = None        # start orientation of the cross-section (match the parent)
    profile_phase: float = None         # cross-section rotation, random if None

    # Nodes
    node_spacing: float = 0.07          # internode length at the base
    node_jitter: float = 0.3            # +- fraction of the spacing
    node_densify: float = 0.5           # spacing shrinks to (1 - x) at the top
    node_start: float = 0.15            # no nodes below this fraction of the length
    node_angle: float = 0.8             # offshoot angle from the stem [rad]
    node_angle_jitter: float = 0.15
    node_up_bias: float = 0.3           # 0..1 tilt of offshoots towards +Z
    phyllotaxis: float = 2.4            # rotation between nodes, golden angle

    # Splitting, hazard per unit of t = s / length: split_rate * t ** split_power
    split_rate: float = 1.5
    split_power: float = 2.0
    split_min: float = 0.35             # no splits below this fraction
    split_children: int = 2
    split_angle: float = 0.5            # fork angle from the stem [rad]

    # Children
    depth: int = 0                      # 0 = main stem
    max_depth: int = 2
    child_preset: str = "offshoot"
    child_length: tuple = (0.25, 0.5)   # offshoot length, fraction of parent length
    child_radius: float = 0.7           # offshoot radius, fraction of parent radius at the node
    wood_base: float = 1.0              # woodiness at the base, 1 brown -> 0 green

    seed: int = 0

    def to_props(self):
        """Params as Blender ID properties (no None / nested objects)."""
        return {k: v for k, v in asdict(self).items() if v is not None and k != "bounds"}


# Presets: (min, max) is sampled uniformly, {option: weight} is a weighted
# choice, and a plain value is used as-is.
STEM_TYPES = {
    "main": dict(
        length=(0.5, 0.8), radius=(0.008, 0.012), taper=(0.35, 0.5),
        flare=(0.3, 0.6), flare_length=(0.015, 0.035),     # root collar thickening at the base
        k_typ=(0.8, 1.8), k_memory=(0.15, 0.3), tropism_strength=(2.5, 4.0),
        squareness=(4.0, 6.0), winding=(-3.0, 3.0),
        node_kink=(0.05, 0.15), radius_noise=(0.04, 0.1), profile_noise=(0.04, 0.09), lump=(0.03, 0.07),
        node_spacing=(0.05, 0.08), node_densify=(0.3, 0.6), node_start=(0.1, 0.2),
        node_angle=(0.6, 0.9), node_up_bias=(0.2, 0.4),
        split_rate=(1.0, 2.5), split_min=(0.35, 0.6), split_children={2: 3, 3: 1},
        split_angle=(0.4, 0.7), child_length=(0.25, 0.5),
    ),
    "offshoot": dict(
        radius=(0.004, 0.007), taper=(0.45, 0.6),
        k_typ=(1.5, 3.0), k_memory=(0.08, 0.2), tropism_strength=(1.0, 2.5),
        squareness=(3.5, 5.0), winding=(-4.0, 4.0),
        node_kink=(0.08, 0.2), radius_noise=(0.04, 0.1), profile_noise=(0.04, 0.09), lump=(0.03, 0.07),
        node_spacing=(0.04, 0.07), node_densify=(0.2, 0.5), node_start=(0.15, 0.3),
        node_angle=(0.6, 1.0), node_up_bias=(0.3, 0.5),
        split_rate=(0.5, 1.5), split_min=(0.4, 0.7), split_children={2: 1},
        split_angle=(0.4, 0.8), child_length=(0.3, 0.5),
    ),
}


@dataclass
class StemNode:
    kind: str                   # "single", "split" or "tip"
    s: float                    # arc length from the stem base [m]
    index: int                  # index into Stem.points
    position: Vector
    tangent: Vector
    normal: Vector              # stem frame n1 at the node
    directions: list            # one per child stem
    radius: float
    wood: float
    shares: list = None         # split: fraction of the parent's cross-section area per child
    children: list = field(default_factory=list)   # child Stems


# --------------------------------------------------------------------------
# Stem
# --------------------------------------------------------------------------

class Stem:
    """One stem: center line, nodes and mesh. Child stems hang off its nodes."""

    def __init__(self, params: StemParams, obstacles=None, env=None):
        self.params = params
        self.env = env          # collision.LocalObstacles: room / other plants, or None
        self.rng = random.Random(params.seed)
        self.phase = self.rng.uniform(0, 2 * math.pi)     # cross-section rotation
        if params.profile_phase is not None:
            self.phase = params.profile_phase
        self.obstacles = obstacles or []                  # pts of other stems
        self.points = []
        self.frames = []        # (tangent, n1, n2) per pt, parallel transported
        self.split = False
        self.nodes = []
        self.obj = None
        self.noise_offset = Vector([self.rng.uniform(-500, 500) for _ in range(3)])
        self.plan_nodes()
        self.center_line()
        self.place_nodes()

    @property
    def grown_length(self):
        return (len(self.points) - 1) * self.params.step_size

    def radius_at(self, s):
        """Tapered radius with the base flare (no node swelling)."""
        p = self.params
        r = p.radius * (1.0 - p.taper * min(s / p.length, 1.0))
        fade = math.exp(-max(s - p.flare_hold, 0.0) / max(p.flare_length, 1e-6))
        grow = 1.0
        if s < p.flare_hold:
            grow = p.base_scale + (1.0 - p.base_scale) * s / p.flare_hold
        return r * (1.0 + p.flare * fade) * grow

    def mesh_radius_at(self, s):
        """radius_at plus node swelling and a rounded tip, used for the mesh."""
        p = self.params
        r = self.radius_at(s)
        swell = 0.0
        for node in self.nodes:
            if node.kind == "single":       # split ends are covered by the children
                w = 1.2 * node.radius
                swell = max(swell, math.exp(-((s - node.s) / w) ** 2))
        r *= 1.0 + p.node_swell * swell
        left = self.grown_length - s
        if self.split:          # hide the end inside the fork children's bases
            hide = 1.5 * self.radius_at(self.grown_length)
            if left < hide:
                r *= 0.6 + 0.4 * left / hide
        else:                   # terminal bud: thickens into a rounded knob around the tip node
            R = self.tip_radius()
            c = left - R                    # distance below the knob centre (< 0 above it)
            if c > 2.0 * R:
                pass
            elif c > 0.0:                   # smooth ramp up to the knob radius
                u = 1.0 - c / (2.0 * R)
                r += (R - r) * u * u * (3.0 - 2.0 * u)
            else:                           # half sphere closing the end
                r = R * math.sqrt(max(1.0 - (c / R) ** 2, 0.04))
        return r

    def tip_radius(self):
        """Radius of the knob at the end of a stem that doesn't fork."""
        p = self.params
        r = self.radius_at(self.grown_length)
        return max(p.tip_swell * r, p.tip_min_radius, r)

    def wood_at(self, s):
        p = self.params
        return p.wood_base * (1.0 - min(s / p.length, 1.0))

    def _tropism_dir(self, pos):
        p = self.params
        if p.tropism_target is not None:
            to = Vector(p.tropism_target) - pos
            return to.normalized() if to.length > 1e-6 else Vector((0, 0, 0))
        return Vector(p.tropism).normalized()

    def _avoid(self, pos, tree, origin):
        """Push away from obstacle pts closer than clearance (ignoring the start)."""
        p = self.params
        push = Vector((0, 0, 0))
        if tree is None:
            return push
        for co, _, d in tree.find_range(pos, p.clearance):
            if d < 1e-6 or (co - origin).length < p.clearance:
                continue
            push += (pos - co).normalized() * (1.0 - d / p.clearance)
        return push

    def center_line(self):  # creates a set of pts for the stem curvature/shape
        p, rng = self.params, self.rng
        ds = p.step_size
        pos = Vector(p.origin)
        origin = pos.copy()
        target = Vector(p.direction).normalized()
        emerge_from = Vector(p.emerge_from).normalized() if p.emerge_from is not None else None
        emerging = emerge_from is not None and p.emerge_length > 0
        d = emerge_from if emerging else target
        n1 = d.orthogonal().normalized()
        if p.profile_normal is not None:
            pn = Vector(p.profile_normal)
            pn -= d * pn.dot(d)
            if pn.length > 1e-6:
                n1 = pn.normalized()
        n2 = d.cross(n1)

        # curvature vector in the (n1, n2) plane
        a = rng.uniform(0, 2 * math.pi)
        k = Vector((math.cos(a), math.sin(a))) * p.k0
        sigma = p.k_typ * math.sqrt(2.0 / p.k_memory)    # stationary std = k_typ

        tree = None
        if self.obstacles:
            tree = KDTree(len(self.obstacles))
            for i, co in enumerate(self.obstacles):
                tree.insert(co, i)
            tree.balance()

        self.points = [pos.copy()]
        self.frames = [(d, n1, n2)]
        kinks = iter(self.node_plan)
        next_kink = next(kinks, None)
        steps = max(2, round(p.length / ds))
        for i in range(1, steps + 1):
            k.x += -k.x / p.k_memory * ds + sigma * math.sqrt(ds) * rng.gauss(0, 1)
            k.y += -k.y / p.k_memory * ds + sigma * math.sqrt(ds) * rng.gauss(0, 1)
            if k.length > p.k_max:
                k *= p.k_max / k.length

            new = d + (n1 * k.x + n2 * k.y) * ds
            new += self._tropism_dir(pos) * p.tropism_strength * ds
            new += self._avoid(pos, tree, origin) * p.avoid_strength * ds
            # steer around the room and other plants (not right at the start: a main
            # stem starts in its pot, a side shoot inside its parent)
            near_start = (pos - origin).length < ENV_START
            if self.env is not None and not near_start:
                new += self.env.push(pos, p.clearance) * p.avoid_strength * ds
            new.normalize()
            s = i * ds
            if emerging and s < p.emerge_length:    # smooth bend out of the parent
                u = s / p.emerge_length
                new = emerge_from.lerp(target, u * u * (3 - 2 * u)).normalized()
            if next_kink is not None and s >= next_kink[0]:  # zigzag away from the side shoot
                radial = n1 * math.cos(next_kink[1]) + n2 * math.sin(next_kink[1])
                new = (new - radial * math.tan(p.node_kink * rng.uniform(0.5, 1.5))).normalized()
                next_kink = next(kinks, None)
            rot = d.rotation_difference(new)
            n1, n2, d = rot @ n1, rot @ n2, new

            pos = pos + d * ds
            if p.bounds is not None and not p.bounds.contains(pos):
                break
            if self.env is not None and not near_start and self.env.blocked(pos, 1.3 * self.radius_at(i * ds)):
                break           # would cut into something solid: the stem ends here
            self.points.append(pos.copy())
            self.frames.append((d, n1, n2))

            # chance to split grows with the length grown
            t = i * ds / p.length
            if t >= p.split_min and p.depth < p.max_depth:     # deepest stems get no children to fork into
                hazard = p.split_rate * t ** p.split_power * ds / p.length
                if rng.random() < 1.0 - math.exp(-hazard):
                    self.split = True
                    break
        return self.points

    def _tilt(self, d, n1, n2, azimuth, angle, up_bias):
        """Direction at angle from the stem tangent, rotated azimuth around it."""
        radial = n1 * math.cos(azimuth) + n2 * math.sin(azimuth)
        out = d * math.cos(angle) + radial * math.sin(angle)
        return out.lerp(Vector((0, 0, 1)), up_bias).normalized()

    def _node(self, kind, i, directions):
        s = i * self.params.step_size
        return StemNode(kind, s, i, self.points[i].copy(), self.frames[i][0].copy(),
                        self.frames[i][1].copy(), directions, self.radius_at(s), self.wood_at(s))

    def plan_nodes(self):
        """Side-shoot (s, azimuth, angle) along the full target length, before
        the center line is grown, so it can kink at each node."""
        p, rng = self.params, self.rng

        def spacing(s):
            t = min(s / p.length, 1.0)
            return p.node_spacing * (1.0 - p.node_densify * t) * (1.0 + rng.uniform(-p.node_jitter, p.node_jitter))

        self.node_plan = []
        azimuth = rng.uniform(0, 2 * math.pi)
        s = p.node_start * p.length + spacing(0.0)
        while s < p.length:
            azimuth += p.phyllotaxis + rng.gauss(0, 0.2)
            angle = p.node_angle + rng.gauss(0, p.node_angle_jitter)
            self.node_plan.append((s, azimuth, angle))
            s += spacing(s)
        return self.node_plan

    def place_nodes(self):
        p, rng = self.params, self.rng
        L = self.grown_length
        self.nodes = []

        for s, azimuth, angle in self.node_plan:
            if s >= L - 0.5 * p.node_spacing:
                break
            i = round(s / p.step_size)
            d, n1, n2 = self.frames[i]
            self.nodes.append(self._node("single", i, [self._tilt(d, n1, n2, azimuth, angle, p.node_up_bias)]))

        end = len(self.points) - 1
        if self.split:
            # Forks are rarely equal: the stronger child takes more of the
            # cross-section and bends away less, the weaker one leans out more.
            d, n1, n2 = self.frames[end]
            n = max(2, p.split_children)
            weights = [rng.uniform(0.55, 1.0) for _ in range(n)]
            shares = [w / sum(weights) for w in weights]
            a0 = rng.uniform(0, 2 * math.pi)
            dirs = [self._tilt(d, n1, n2, a0 + 2 * math.pi * c / n + rng.gauss(0, 0.25),
                               p.split_angle * (1.0 - sh) * n / (n - 1) * rng.uniform(0.85, 1.15),
                               p.node_up_bias * 0.5)
                    for c, sh in enumerate(shares)]
            node = self._node("split", end, dirs)
            node.shares = shares
            self.nodes.append(node)
        else:
            # the tip leaves grow from the centre of the end knob, inside it
            R = self.tip_radius()
            s = max(L - R, 0.0)
            i = min(int(s / p.step_size), end - 1) if end > 0 else 0
            node = self._node("tip", i, [])
            if end > 0:                     # exactly at the knob centre, between two points
                node.position = self.points[i].lerp(self.points[i + 1], s / p.step_size - i)
            node.s, node.radius = s, R
            self.nodes.append(node)
        return self.nodes

    def walk(self):
        """This stem and all its descendants, depth first."""
        yield self
        for node in self.nodes:
            for child in node.children:
                yield from child.walk()

    def build_mesh(self, name="Stem"):
        p = self.params
        m = p.profile_points
        e = max(p.squareness, 2.0)
        off = self.noise_offset
        verts, wood, streak = [], [], []
        s0 = off.x % 10.0                       # each stem gets its own part of the streak pattern
        # rings at the centre-line points, with extra rings over the end knob so it stays round
        samples = []
        knob = None if self.split else self.grown_length - 3.0 * self.tip_radius()
        for i, (pos, frame) in enumerate(zip(self.points, self.frames)):
            samples.append((i * p.step_size, pos, frame))
            if knob is not None and i + 1 < len(self.points) and (i + 1) * p.step_size > knob:
                for k in range(1, 4):
                    f = k / 4
                    samples.append(((i + f) * p.step_size, pos.lerp(self.points[i + 1], f), frame))
        for s, pos, (d, n1, n2) in samples:
            r, w = self.mesh_radius_at(s), self.wood_at(s)
            # imperfections fade in after a fork base, which must stay inside the parent
            fade = min(s / p.flare_hold, 1.0) if p.flare_hold > 0 else 1.0
            if self.split:      # ...and so must the end of a stem that forks
                fade *= min((self.grown_length - s) / (4.0 * self.radius_at(self.grown_length)), 1.0)
            f = p.noise_scale * s
            r *= 1.0 + p.radius_noise * fade * noise.noise(Vector((f, 0.0, 0.0)) + off)
            # slowly drifting low harmonics: lopsided, oval, unevenly cornered profile
            harmonics = [(k, p.profile_noise * fade * noise.noise(Vector((f, 3.1 * k, 0.0)) + off),
                          math.pi * noise.noise(Vector((0.5 * f, 7.7 * k, 1.0)) + off))
                         for k in (1, 2, 3)]
            for j in range(m):
                th = 2 * math.pi * j / m + self.phase + p.winding * s
                c, sn = math.cos(th), math.sin(th)
                rf = (abs(c) ** e + abs(sn) ** e) ** (-1.0 / e)    # rounded square
                rf *= 1.0 + sum(a * math.cos(k * th + ph) for k, a, ph in harmonics)
                radial = n1 * c + n2 * sn
                v = pos + radial * (r * rf)
                v += radial * (r * p.lump * fade * noise.noise(v * p.lump_scale + off))
                verts.append(v)
                wood.append(w)
                streak += (c, sn, s0 + s)       # around (no seam) and along the stem

        rings = len(samples)
        faces = [(i * m + j, i * m + (j + 1) % m, (i + 1) * m + (j + 1) % m, (i + 1) * m + j)
                 for i in range(rings - 1) for j in range(m)]
        faces.append(tuple(reversed(range(m))))                       # base cap
        faces.append(tuple((rings - 1) * m + j for j in range(m)))    # tip cap

        me = bpy.data.meshes.new(name)
        me.from_pydata([tuple(v) for v in verts], [], faces)
        attr = me.attributes.new("stem_wood", 'FLOAT', 'POINT')
        attr.data.foreach_set("value", wood)
        attr = me.attributes.new("stem_streak", 'FLOAT_VECTOR', 'POINT')
        attr.data.foreach_set("vector", streak)
        smooth = [True] * len(me.polygons)
        smooth[-2:] = [False, False]
        me.polygons.foreach_set("use_smooth", smooth)
        me.update()
        return me


# --------------------------------------------------------------------------
# Generator
# --------------------------------------------------------------------------

class StemGenerator:
    """Samples random StemParams and grows stems with their offshoots."""

    def __init__(self, seed=None, presets=None):
        self.presets = {**STEM_TYPES, **(presets or {})}
        self.seed = seed if seed is not None else random.randrange(2 ** 31)
        self.rng = random.Random(self.seed)

    def _draw(self, f, v):
        if isinstance(v, dict):
            options, weights = zip(*v.items())
            return self.rng.choices(options, weights=weights)[0]
        if isinstance(v, tuple) and f.type not in (tuple, "tuple"):
            lo, hi = v
            return self.rng.randint(int(lo), int(hi)) if f.type in (int, "int") else self.rng.uniform(lo, hi)
        return v

    def sample(self, preset="main", **overrides):
        """Draw one random StemParams. Keyword overrides are used as-is."""
        ranges = self.presets[preset]
        kw = {f.name: self._draw(f, ranges[f.name]) for f in fields(StemParams) if f.name in ranges}
        kw.update(overrides)
        kw.setdefault("seed", self.rng.randrange(2 ** 31))
        return StemParams(**kw)

    def grow(self, params: StemParams, obstacles=None):
        """Grow a stem and, recursively, child stems at its nodes."""
        obstacles = obstacles if obstacles is not None else []
        stem = Stem(params, obstacles)
        obstacles.extend(stem.points)
        p = params
        if p.depth >= p.max_depth:
            return stem

        for node in stem.nodes:
            shares = node.shares or [None] * len(node.directions)
            for d, share in zip(node.directions, shares):
                cp = self.child_params(stem, node, d, share)
                if cp is not None:
                    node.children.append(self.grow(cp, obstacles))
        return stem

    def child_params(self, stem, node, d, share=None):
        """StemParams for a child growing from node in direction d, or None
        if it would be too short. share is the fork's area share (split nodes)."""
        p = stem.params
        if node.kind == "split":
            # forks carry on the remaining length; area is conserved
            # (r_parent^2 = sum r_child^2), and each child starts a bit
            # inside the parent end along its tangent, flared to the
            # parent radius, so the fork reads as one Y-shaped piece
            n = len(node.directions)
            length = (max(p.length - stem.grown_length, 0.3 * p.length)
                      * self.rng.uniform(0.75, 1.05) * math.sqrt(share * n))
            radius = node.radius * math.sqrt(share)
            overlap = node.radius * 1.8
            origin = node.position - node.tangent * overlap
            emerge_from = node.tangent
            emerge_length = node.radius * self.rng.uniform(4.0, 6.0)
            flare = node.radius / radius - 1.0
            hold = overlap
            base_scale = 0.9
            # same cross-section orientation as the parent at the node
            normal = tuple(node.normal)
            phase = stem.phase + p.winding * (node.s - overlap)
            wood = node.wood
        else:
            # side shoot: starts inside the parent, angled halfway,
            # with a small collar where it leaves the stem
            length = p.length * self.rng.uniform(*p.child_length)
            radius = node.radius * p.child_radius
            origin = node.position
            emerge_from = node.tangent.lerp(d, 0.5).normalized()
            emerge_length = node.radius * self.rng.uniform(2.5, 4.0)
            flare = self.rng.uniform(0.25, 0.45)
            hold = 0.0
            base_scale = 1.0
            normal = phase = None
            wood = node.wood * 0.8
        if length < 4 * p.step_size:
            return None
        return self.sample(p.child_preset, origin=tuple(origin), direction=tuple(d),
                           length=length, radius=radius, depth=p.depth + 1,
                           max_depth=p.max_depth, wood_base=wood,
                           emerge_from=tuple(emerge_from), emerge_length=emerge_length,
                           flare=flare, flare_length=node.radius * 1.5, flare_hold=hold, base_scale=base_scale,
                           profile_normal=normal, profile_phase=phase,
                           bounds=p.bounds, step_size=p.step_size)

    def create_random(self, name="Stem", collection=None, preset="main", **overrides):
        return self.create(self.sample(preset, **overrides), name, collection)

    def create(self, params: StemParams, name="Stem", collection=None):
        """Grow the stem tree and link it as objects. Returns the root Stem."""
        collection = collection or bpy.context.scene.collection
        root = self.grow(params)
        mat = build_stem_material(f"{name}_mat", random.Random(params.seed))
        self._link(root, name, collection, mat, None)
        return root

    def _link(self, stem, name, collection, mat, parent):
        me = stem.build_mesh(name)
        me.materials.append(mat)
        obj = bpy.data.objects.new(name, me)
        collection.objects.link(obj)
        obj.parent = parent
        obj["stem"] = stem.params.to_props()
        obj["node_kinds"] = ",".join(n.kind for n in stem.nodes)
        stem.obj = obj
        for k, node in enumerate(stem.nodes):
            for c, child in enumerate(node.children):
                self._link(child, f"{name}.{k}{'abc'[c] if c < 3 else c}", collection, mat, obj)


# --------------------------------------------------------------------------
# Material
# --------------------------------------------------------------------------

def _rgb(h, s, v):
    r, g, b = colorsys.hsv_to_rgb(h % 1.0, min(max(s, 0.0), 1.0), min(max(v, 0.0), 1.0))
    return (r ** 2.2, g ** 2.2, b ** 2.2, 1.0)   # display -> linear


def build_stem_material(name="Stem_mat", rng=None):
    """green (young) -> dark green -> brown (woody) along the stem_wood attribute,
    with spotty purple-brown streaks along the stem (stem_streak attribute)."""
    rng = rng or random.Random()
    mat = bpy.data.materials.new(name)
    if mat.node_tree is None:             # Blender < 5
        mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    new, link = nt.nodes.new, nt.links.new

    attr = new('ShaderNodeAttribute')
    attr.attribute_name = "stem_wood"
    noise = new('ShaderNodeTexNoise')
    noise.inputs["Scale"].default_value = 40.0
    jitter = new('ShaderNodeMath')            # wood + (noise - 0.5) * 0.2
    jitter.operation = 'MULTIPLY_ADD'
    link(noise.outputs["Fac"], jitter.inputs[0])
    jitter.inputs[1].default_value = 0.2
    jitter.inputs[2].default_value = -0.1
    fac = new('ShaderNodeMath')
    fac.operation = 'ADD'
    link(attr.outputs["Fac"], fac.inputs[0])
    link(jitter.outputs[0], fac.inputs[1])

    h = rng.uniform(0.26, 0.31)
    ramp = new('ShaderNodeValToRGB')
    els = ramp.color_ramp.elements
    els[0].position, els[0].color = 0.0, _rgb(h, rng.uniform(0.6, 0.75), rng.uniform(0.4, 0.5))
    els[1].position, els[1].color = 1.0, _rgb(rng.uniform(0.07, 0.1), 0.55, rng.uniform(0.25, 0.32))
    mid = els.new(rng.uniform(0.4, 0.55))
    mid.color = _rgb(h + 0.02, 0.75, rng.uniform(0.2, 0.26))
    link(fac.outputs[0], ramp.inputs["Fac"])

    # Imperfections, in object space (metres) so all stems share one scale:
    # stretched noise for fine streaks along the stem, blotches that darken
    # the colour, and a two-scale bump for an uneven, slightly rough skin.
    coord = new('ShaderNodeTexCoord')
    streak = new('ShaderNodeTexNoise')
    streak.inputs["Scale"].default_value = 600.0
    streak.inputs["Detail"].default_value = 3.0
    streak.inputs["Distortion"].default_value = 2.0
    link(coord.outputs["Object"], streak.inputs["Vector"])
    blotch = new('ShaderNodeTexNoise')
    blotch.inputs["Scale"].default_value = 60.0
    blotch.inputs["Detail"].default_value = 5.0
    link(coord.outputs["Object"], blotch.inputs["Vector"])

    blotch_mask = new('ShaderNodeMapRange')       # only the noise peaks become blotches
    blotch_mask.inputs["From Min"].default_value = 0.55
    blotch_mask.inputs["From Max"].default_value = 0.75
    blotch_mask.inputs["To Max"].default_value = rng.uniform(0.3, 0.5)
    link(blotch.outputs["Fac"], blotch_mask.inputs["Value"])
    dark = new('ShaderNodeMix')
    dark.data_type = 'RGBA'
    dark.blend_type = 'MULTIPLY'
    link(blotch_mask.outputs["Result"], dark.inputs[0])
    link(ramp.outputs["Color"], dark.inputs[6])
    dark.inputs[7].default_value = (0.45, 0.4, 0.3, 1.0)

    # Purple-brown (anthocyanin) striations along the stem: contour lines of a noise
    # that is stretched along the stem (stem_streak = cos, sin around, s along),
    # broken into dashes and spots by a second noise, strongest on woody parts.
    def math_node(op, *values, clamp=False):
        n = new('ShaderNodeMath')
        n.operation, n.use_clamp = op, clamp
        for sock, v in zip(n.inputs, values):
            if isinstance(v, bpy.types.NodeSocket):
                link(v, sock)
            else:
                sock.default_value = v
        return n.outputs[0]

    def stretched_noise(scale_around, scale_along, detail, w):
        vec = new('ShaderNodeVectorMath')
        vec.operation = 'MULTIPLY'
        link(sattr.outputs["Vector"], vec.inputs[0])
        vec.inputs[1].default_value = (scale_around, scale_around, scale_along)
        n = new('ShaderNodeTexNoise')
        n.noise_dimensions = '4D'
        n.inputs["Scale"].default_value = 1.0
        n.inputs["Detail"].default_value = detail
        n.inputs["W"].default_value = w
        link(vec.outputs["Vector"], n.inputs["Vector"])
        return n.outputs["Fac"]

    sattr = new('ShaderNodeAttribute')
    sattr.attribute_name = "stem_streak"
    w = rng.uniform(0, 100)
    around = rng.uniform(5.0, 7.0)                    # more = more lines around the stem
    lines = stretched_noise(around, rng.uniform(8.0, 14.0), 2.0, w)
    width = rng.uniform(0.045, 0.07)
    lines = math_node('SUBTRACT', 1.0, math_node('DIVIDE', math_node('ABSOLUTE', math_node('SUBTRACT', lines, 0.5)),
                                                width), clamp=True)
    lines = math_node('MULTIPLY', lines, 1.6, clamp=True)                  # solid core, soft edges
    broken = stretched_noise(around * 0.7, rng.uniform(40.0, 80.0), 3.0, w + 7.3)
    broken = math_node('MULTIPLY', math_node('SUBTRACT', broken, rng.uniform(0.3, 0.4)), 6.0, clamp=True)
    amount = rng.uniform(0.75, 1.0)                   # cultivar: how much anthocyanin
    strength = math_node('MULTIPLY', math_node('MULTIPLY_ADD', attr.outputs["Fac"], 0.3, 0.7), amount)
    streak_fac = math_node('MULTIPLY', math_node('MULTIPLY', lines, broken), strength, clamp=True)
    purple = new('ShaderNodeMix')
    purple.data_type = 'RGBA'
    link(streak_fac, purple.inputs[0])
    link(dark.outputs[2], purple.inputs[6])
    purple.inputs[7].default_value = _rgb(rng.uniform(0.88, 1.03), rng.uniform(0.5, 0.7), rng.uniform(0.16, 0.24))

    streaked = new('ShaderNodeMix')
    streaked.data_type = 'RGBA'
    streaked.blend_type = 'OVERLAY'
    streaked.inputs[0].default_value = 0.25
    link(purple.outputs[2], streaked.inputs[6])
    link(streak.outputs["Color"], streaked.inputs[7])

    rough = new('ShaderNodeMapRange')
    rough.inputs["To Min"].default_value = rng.uniform(0.4, 0.5)
    rough.inputs["To Max"].default_value = rng.uniform(0.6, 0.75)
    link(blotch.outputs["Fac"], rough.inputs["Value"])

    bump_fine = new('ShaderNodeBump')
    bump_fine.inputs["Strength"].default_value = 0.15
    bump_fine.inputs["Distance"].default_value = 0.0005
    link(streak.outputs["Fac"], bump_fine.inputs["Height"])
    bump = new('ShaderNodeBump')
    bump.inputs["Strength"].default_value = 0.25
    bump.inputs["Distance"].default_value = 0.001
    link(blotch.outputs["Fac"], bump.inputs["Height"])
    link(bump_fine.outputs["Normal"], bump.inputs["Normal"])

    bsdf = new('ShaderNodeBsdfPrincipled')
    link(rough.outputs["Result"], bsdf.inputs["Roughness"])
    link(streaked.outputs[2], bsdf.inputs["Base Color"])
    link(bump.outputs["Normal"], bsdf.inputs["Normal"])
    out = new('ShaderNodeOutputMaterial')
    link(bsdf.outputs["BSDF"], out.inputs["Surface"])

    for x, n in enumerate((attr, noise, jitter, fac, ramp, dark, streaked, bsdf, out)):
        n.location = (x * 220, 0)
    for x, n in enumerate((coord, streak, blotch, blotch_mask, rough, bump_fine, bump)):
        n.location = (x * 220, -400)
    mat.diffuse_color = els[1].color
    return mat


# --------------------------------------------------------------------------
# Example: a row of random plants (only when run as the script itself)
# --------------------------------------------------------------------------

if __name__ == "__main__":
    coll = bpy.data.collections.get("Stems")
    if coll is not None:
        for obj in list(coll.objects):
            me = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            if me.users == 0:
                bpy.data.meshes.remove(me)
        bpy.data.collections.remove(coll)
    coll = bpy.data.collections.new("Stems")
    bpy.context.scene.collection.children.link(coll)

    gen = StemGenerator()
    for i in range(4):
        root = gen.create_random(f"Plant_{i}", coll)
        root.obj.location = (i * 0.5 - 0.75, 0, 0)
        stems = list(root.walk())
        print(f"Plant_{i}: {len(stems)} stems, {sum(len(s.nodes) for s in stems)} nodes, "
                f"main stem split: {root.split}")
    print("seed", gen.seed)
