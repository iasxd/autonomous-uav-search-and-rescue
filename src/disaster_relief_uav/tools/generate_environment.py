#!/usr/bin/env python3
"""Generate the Gazebo environment: a flooded village in the north Bihar plains, India.

Writes (relative to the disaster_relief_uav package):
  models/relief_materials/textures/*.png   procedural textures (shared)
  models/flood_village/                    ALL static scenery, merged into one mesh per material
  models/medkit/                           the droppable package
  worlds/disaster_zone.sdf                 the world (scenery, survivors, UAV, payloads)
  config/survivors_ground_truth.yaml       ground truth for evaluating detections

Props are defined as prefabs and placed by the layout tables below, then baked: the ~200 placed objects
cost Gazebo one entity and one draw call per material instead of hundreds of each.

Pure standard library: run it with any python3 >= 3.8.
    python3 tools/generate_environment.py [--seed N] [--skip-textures]
"""
import argparse
import math
import os
import random
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from procgen import textures as T  # noqa: E402
from procgen.meshes import Mesh, blob, box, disc, frustum, gable_roof, walls  # noqa: E402

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(PKG, 'models')
WORLDS = os.path.join(PKG, 'worlds')
CONFIG = os.path.join(PKG, 'config')

WORLD_NAME = 'disaster_zone'
SCENERY = 'flood_village'
# Geodetic origin of the Gazebo world (ENU): the flood-prone plains near Darbhanga, Bihar.
ORIGIN_LAT, ORIGIN_LON, ORIGIN_ALT = 26.1542, 85.8918, 48.0

# ---- mission-relevant layout constants (keep in sync with config/mission.yaml)
UAV_NAME = 'x500_relief_0'
UAV_POSE = (0.0, 0.0, 0.04)            # on top of the helipad (pad is 4 cm high)
SEARCH_AREA = (15.0, 75.0, -30.0, 30.0)  # x_min, x_max, y_min, y_max (world ENU)
# Payload bays (relative to UAV base_link): a row along body X, under the frame.
BAY_OFFSETS_X = (-0.105, 0.0, 0.105)
BAY_Z = -0.065                         # package centre below base_link
BASE_LINK_Z = 0.24                     # x500_base puts base_link 0.24 m above model origin

SURVIVORS = [  # (id, model, x, y, yaw): stranded on the embankment and on patches of high ground
    (1, 'villager_man_white', 23.0, -14.5, 0.6),
    (2, 'villager_woman_red', 29.0, 7.0, 2.1),
    (3, 'villager_man_blue', 36.5, 27.5, -1.2),
    (4, 'villager_woman_green', 57.0, 19.0, 0.3),
    (5, 'villager_man_orange', 68.0, -11.5, -2.4),
    (6, 'villager_sitting', 62.0, -25.0, 1.0),
]

# ---- terrain: land is flat at z = 0 and slopes under the flood water at its edges
WATER_Z = -0.14
EXTENT = (-70.0, 125.0, -72.0, 72.0)   # detailed terrain; only flood water beyond it
EMBANKMENT = [(-95, -17), (10, -14), (40, -15), (80, -10), (140, -13)]
LANE = [(36, -14), (35, 8), (37, 33)]
BREACH = (48.0, 55.0)                  # x range where the river broke through the embankment
LAND = [  # (x, y, radius): high ground
    (-8, 0, 20), (30, 12, 10), (58, 19, 11), (63, -25, 8), (46, 4, 5.5), (37, 30, 7), (21, 24, 5),
    (-36, 30, 15), (-48, -36, 13), (18, 54, 13), (66, 52, 10), (102, 24, 14), (104, -38, 12), (20, -56, 11),
    (-8, 24, 12),
]
PADDY = [  # (x0, y0, x1, y1) flooded rice fields
    (41, 22, 49, 36), (50, 33, 62, 43), (80, 0, 92, 13), (80, 14, 91, 26), (12, -42, 25, -31), (26, -45, 40, -33),
    (-30, -44, -14, -24), (14, 33, 29, 42), (-28, 42, -12, 56),
]

BUILDINGS = [  # (prefab, x, y, z, yaw): negative z = standing in the flood
    ('pucca_blue', 24.5, 17, 0, 0.1), ('hut', 37.5, 15, 0, 1.5), ('temple', 46, 4.5, 0, -1.57),
    ('two_storey', 63, 25.5, 0, 3.3), ('hut', 51, 13.5, 0, 0.5), ('tin_house', 64.5, 14, -0.15, 1.2),
    ('hut_collapsed', 66.5, -30.5, 0, 0.4), ('pucca_pink', 43, -25, -1.3, 0.15), ('tin_house', 52, -28, -1.4, 0.9),
    ('hut', 32, -23.5, -1.2, 0.3), ('brick_house', 17, 8, -1.0, -0.2), ('pucca_pink', 71, 3, -1.2, 1.4),
    ('hut', 46, 28.5, -1.1, 2.0), ('hut_collapsed', 20.5, -25, -0.5, 1.1), ('brick_house', 74, -22, -1.1, 0.3),
    # around the search area
    ('school', -10, 24, 0, math.pi), ('two_storey', -36, 32, 0, 0.4), ('pucca_blue', -46, -35, 0, 1.0),
    ('hut', -38, 22, 0, 0.2), ('pucca_pink', 20, 55, 0, 2.8), ('hut', 13, 50, 0, 0.7), ('brick_house', 66, 53, 0, 2.9),
    ('two_storey', 101, 26, 0, 1.4), ('hut', 108, 18, 0, 0.5), ('tin_house', 104, -39, 0, 0.2),
    ('brick_house', 88, -30, -1.3, 1.1), ('hut', 22, -57, 0, 0.3), ('pucca_blue', 90, 42, -1.4, 0.5),
]

PROPS = [  # (prefab, x, y, z, yaw)
    ('bus', 57.5, -17.0, -0.8, 0.5), ('rickshaw', 31, -13.3, 0, 0.1), ('rickshaw', 34.0, 2, 0, 1.6),
    ('boat', 27, -20.5, -0.25, 0.4), ('boat', 41, 12, -0.25, 2.2), ('boat', 72.5, 13, -0.25, 1.2),
    ('rescue_boat', 11, -20.5, -0.2, 0.2), ('rescue_boat', 52, -8, -0.2, 1.8),
    ('haystack', 22.5, 24.5, 0, 0), ('haystack', 64, 19.5, 0, 0), ('haystack', -33, 22, 0, 0),
    ('shelter_blue', 15.5, -12.6, 0, 0.05), ('shelter_orange', 77, -8.5, 0, 0.1), ('shelter_blue', 81, -12.0, 0, 0.0),
    ('shelter_orange', -25, -14.2, 0, 0.05), ('shelter_blue', -31, -16.8, 0, 0.0),
    ('sandbags', 45.5, -17.5, 0, 0.9), ('sandbags', 45.8, -12, 0, 2.0), ('sandbags', 58, -10.5, 0, 1.2),
    ('handpump', 33, 10, 0, 0.3), ('handpump', 55, 25, 0, 2.0),
    ('slabs', 51, -14.5, -0.35, 0.4), ('planks', 50, -2, -0.16, 0.5), ('planks', 39, -20, -0.16, 1.9),
    ('planks', 69, -17, -0.16, 2.6), ('planks', 22, 1.5, -0.16, 1.0),
    ('pole', 12, -17.6, 0, 0), ('pole', 28, -18.0, 0, 0), ('pole', 43.5, -18.0, -0.2, 0), ('pole', 64, -14.8, 0, 0),
    ('pole', 80, -13.2, 0, 0), ('pole', -20, -18.2, 0, 0), ('pole', -45, -19.0, 0, 0), ('pole', 100, -14.6, 0, 0),
    ('pole_fallen', 55, -5.5, -0.15, 2.4),
    # relief base
    ('helipad', 0, 0, 0, 0), ('tent_orange', -14, 8, 0, 0), ('tent_blue', -14, -6, 0, 0),
    ('tent_orange', -20, 1, 0, math.pi / 2), ('crates', -8, 9.5, 0, 0.2), ('crates', -9.5, 11, 0, 1.0),
    ('crates', -8.5, -8.5, 0, 0.5),
]

VEGETATION = [  # (prefab, x, y): palms and mangoes by the houses, bananas at the water's edge
    ('palm_a', 20, 20.5), ('palm_b', 31.5, 17.5), ('mango', 21.5, 12), ('banana', 37.5, 10), ('palm_a', 42.5, 8),
    ('palm_b', 49.5, 1.5), ('palm_a', 66.5, 20.5), ('banana', 52, 22.5), ('mango', 58.5, 29.5), ('palm_b', 50.5, 18.5),
    ('palm_a', 57, -28.5), ('banana', 69, -24), ('palm_b', 40, 33.5), ('banana', 31, 31), ('bush', 41, -11.5),
    ('bush', 73.5, -7.5), ('bush', 26, 2.5), ('bush', 61, -19.5), ('palm_a', 38.5, -29), ('mango', 75, 27),
]


# =============================================================================
# SDF helpers
# =============================================================================
def f3(v):
    return ' '.join('%.4g' % x for x in v)


def material_xml(tex, double_sided=False, roughness=0.92, color=None):
    if tex is None:
        c = color or (0.2, 0.2, 0.2)
        return ('<material><ambient>%s 1</ambient><diffuse>%s 1</diffuse>'
                '<specular>0.1 0.1 0.1 1</specular></material>' % (f3(c), f3(c)))
    return ('<material><ambient>1 1 1 1</ambient><diffuse>1 1 1 1</diffuse>'
            '<specular>0.08 0.08 0.08 1</specular>%s'
            '<pbr><metal><albedo_map>model://relief_materials/textures/%s.png</albedo_map>'
            '<roughness>%.2f</roughness><metalness>0</metalness></metal></pbr></material>'
            % ('<double_sided>true</double_sided>' if double_sided else '', tex, roughness))


def write_model_config(d, name, description):
    with open(os.path.join(d, 'model.config'), 'w') as f:
        f.write('<?xml version="1.0"?>\n<model>\n  <name>%s</name>\n  <version>1.0</version>\n'
                '  <sdf version="1.9">model.sdf</sdf>\n  <author><name>disaster_relief_uav generator</name>'
                '</author>\n  <description>%s</description>\n</model>\n' % (name, description))


class Scene:
    """Bakes placed prefabs into one mesh per material, plus simple collision shapes."""
    DOUBLE_SIDED = {'palm_leaf', 'banana_leaf', 'tarp_blue', 'tarp_orange', 'thatch', 'tin_sheet', 'leaves',
                    'wood_planks'}
    FLAT = {'flood_water', 'monsoon_grass', 'ground_mud', 'paddy', 'hyacinth', 'road', 'helipad'}  # cast no shadow

    def __init__(self):
        self.mesh = {}
        self.cols = []
        self.placed = 0

    def add(self, tex, mesh):
        self.mesh.setdefault(tex, Mesh()).add(mesh)

    def place(self, prefab, x, y, z=0.0, yaw=0.0):
        parts, cols = prefab
        for tex, m in parts:
            self.add(tex, m.transformed((x, y, z), (0, 0, yaw)))
        c, s = math.cos(yaw), math.sin(yaw)
        for size, (px, py, pz) in cols:
            self.cols.append((size, (x + c * px - s * py, y + s * px + c * py, z + pz, 0, 0, yaw)))
        self.placed += 1

    def write(self, name):
        d = os.path.join(MODELS, name)
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(os.path.join(d, 'meshes'))
        xml = []
        for key, m in sorted(self.mesh.items(), key=lambda kv: str(kv[0])):
            colour = None if isinstance(key, str) else key
            n = key if colour is None else 'colour_%02x%02x%02x' % tuple(int(255 * c) for c in colour)
            m.write_obj(os.path.join(d, 'meshes', n + '.obj'), 'disaster_relief_uav: %s/%s' % (name, n))
            xml.append('<visual name="%s"><cast_shadows>%s</cast_shadows><geometry><mesh><uri>model://%s/meshes/%s.obj'
                       '</uri></mesh></geometry>%s</visual>'
                       % (n, 'false' if n in self.FLAT else 'true', name, n,
                          material_xml(None if colour else n, n in self.DOUBLE_SIDED,
                                       0.3 if n == 'flood_water' else 0.92, colour)))
        # One plane for all ground, water included: nothing in the mission touches down on water.
        xml.append('<collision name="ground"><geometry><plane><normal>0 0 1</normal><size>1000 1000</size></plane>'
                   '</geometry><surface><friction><ode><mu>1.0</mu><mu2>1.0</mu2></ode></friction></surface></collision>')
        for k, (size, pose) in enumerate(self.cols):
            xml.append('<collision name="c%d"><pose>%s</pose><geometry><box><size>%s</size></box></geometry></collision>'
                       % (k, f3(pose), f3(size)))
        with open(os.path.join(d, 'model.sdf'), 'w') as f:
            f.write('<?xml version="1.0"?>\n<!-- GENERATED by tools/generate_environment.py -->\n<sdf version="1.9">\n'
                    '<model name="%s">\n  <static>true</static>\n  <link name="link">\n    %s\n  </link>\n</model>\n</sdf>\n'
                    % (name, '\n    '.join(xml)))
        write_model_config(d, name, 'Flooded village, north Bihar (all static scenery)')
        return len(self.mesh), sum(len(m.F) for m in self.mesh.values())


# =============================================================================
# Prefabs: ([(texture or rgb colour, mesh), ...], [(box size, centre), ...])
# =============================================================================
BLACK, RUBBER, ORANGE = (0.03, 0.03, 0.035), (0.05, 0.05, 0.05), (0.85, 0.3, 0.05)
YELLOW, GREEN, SAFFRON = (0.85, 0.62, 0.05), (0.05, 0.3, 0.1), (0.9, 0.35, 0.02)


def wobble(lo, hi):
    return lambda th, t, rng: rng.uniform(lo, hi)


def water_tank(x, y, z):
    """The black rooftop tank found on most Indian houses."""
    t = frustum(0.55, 0.55, 0.95, segs=10, caps=(False, False))
    t.add(frustum(0.55, 0.2, 0.22, segs=10, caps=(False, True)).transformed((0, 0, 0.95)))
    return BLACK, t.transformed((x, y, z))


def pucca_house(colour, L=8.0, W=6.0, floors=1):
    """Brick-and-cement house: painted walls, flat roof with parapet, stair room, water tank."""
    H = 3.1
    side, front = 'wall_' + colour, 'wall_%s_door' % colour
    parts = []
    for fl in range(floors):
        for k, m in walls(L, W, H).items():
            parts.append((front if k == 'front' and fl == 0 else side, m.transformed((0, 0, fl * H))))
    top = H * floors
    parts.append(('concrete', box(L + 0.5, W + 0.5, 0.15, center=(0, 0, top + 0.075))))
    if floors > 1:
        parts.append(('concrete', box(L + 1.6, W + 0.5, 0.12, center=(0, 0, H))))
    rim = Mesh()
    for sx, sy, px, py in ((L + .5, .14, 0, W / 2 + .18), (L + .5, .14, 0, -W / 2 - .18),
                           (.14, W + .5, L / 2 + .18, 0), (.14, W + .5, -L / 2 - .18, 0)):
        rim.add(box(sx, sy, 0.6, center=(px, py, top + 0.45)))
    parts.append(('concrete', rim))
    for m in walls(2.2, 2.4, 2.1).values():
        parts.append((side, m.transformed((-L / 2 + 1.4, -W / 2 + 1.5, top + 0.15))))
    parts.append(('concrete', box(2.5, 2.7, 0.12, center=(-L / 2 + 1.4, -W / 2 + 1.5, top + 2.3))))
    parts.append(water_tank(L / 2 - 1.1, W / 2 - 1.1, top + 0.15))
    return parts, [((L, W, top + 0.6), (0, 0, (top + 0.6) / 2))]


def brick_house():
    """Unplastered brick, unfinished: pillars stick out of the roof for a floor to come."""
    L, W, H = 7.0, 5.5, 3.0
    parts = [('brick', m) for m in walls(L, W, H).values()]
    parts.append((BLACK, box(1.1, 0.06, 2.1, center=(0, W / 2 + 0.02, 1.05)).add(
        box(1.0, 0.06, 1.0, center=(-2.2, W / 2 + 0.02, 1.7))).add(box(1.0, 0.06, 1.0, center=(2.2, W / 2 + 0.02, 1.7)))))
    roof = box(L + 0.4, W + 0.4, 0.15, center=(0, 0, H + 0.075))
    for sx in (-1, 1):
        for sy in (-1, 1):
            roof.add(box(0.28, 0.28, 0.9, center=(sx * (L / 2 - .2), sy * (W / 2 - .2), H + 0.6)))
    parts.append(('concrete', roof))
    return parts, [((L, W, H + 0.2), (0, 0, H / 2))]


def gable_house(wall, roof_tex, L, W, H, rise, over):
    roof, gables = gable_roof(L, W, rise, overhang=over)
    parts = [(wall, m) for m in walls(L, W, H).values()]
    parts += [(roof_tex, roof.transformed((0, 0, H))), (wall, gables.transformed((0, 0, H))),
              (BLACK, box(0.9, 0.06, 1.7, center=(0.3, W / 2 + 0.02, 0.85)))]
    return parts, [((L, W, H + rise * 0.6), (0, 0, (H + rise * 0.6) / 2))]


def hut_collapsed(seed):
    rng = random.Random(seed)
    roof, gables = gable_roof(5.0, 4.0, 1.5, overhang=0.5)
    parts = [('thatch', roof.transformed((0.4, 0, 0.55), (0.22, 0.14, 0))),
             ('mud_wall', blob(2.9, 2.3, 0.7, nlat=5, nlon=11, amp=0.3, seed=seed, hemisphere=True))]
    sticks = Mesh()
    for _ in range(6):
        sticks.add(box(2.6, 0.1, 0.1).transformed((rng.uniform(-2.5, 2.5), rng.uniform(-2.2, 2.2), 0.3),
                                                  (0, rng.uniform(-.2, .2), rng.uniform(0, 3.1))))
    parts.append(('wood_planks', sticks))
    return parts, [((5.0, 4.0, 1.4), (0, 0, 0.7))]


def temple():
    """Small village shrine with a curved shikhara and a saffron flag."""
    parts = [('concrete', box(5.2, 4.4, 0.4, center=(0, 0, 0.2)))]
    parts += [('temple', m.transformed((0.6, 0, 0.4))) for m in walls(3.0, 3.0, 2.6).values()]
    parts.append((BLACK, box(0.06, 1.0, 1.8, center=(-0.92, 0, 1.3))))
    z, r = 3.0, 2.1
    tower = Mesh()
    for r1, h in ((1.85, 0.9), (1.45, 0.9), (0.95, 0.8), (0.4, 0.6)):
        tower.add(frustum(r, r1, h, segs=8, caps=(False, False)).transformed((0.6, 0, z), (0, 0, math.pi / 8)))
        z, r = z + h, r1
    tower.add(blob(0.5, 0.5, 0.22, nlat=4, nlon=8, amp=0.0).transformed((0.6, 0, z + 0.1)))
    parts.append(('temple', tower))
    flag = frustum(0.03, 0.03, 1.6, segs=5).transformed((0.6, 0, z + 0.2))
    parts += [(YELLOW, flag), (SAFFRON, box(0.9, 0.03, 0.5, center=(1.07, 0, z + 1.5)))]
    return parts, [((4.0, 4.0, 5.0), (0.6, 0, 2.5))]


def school():
    """Government school on high ground, used as the relief camp."""
    L, W, H = 16.0, 6.0, 3.2
    parts = []
    for k in (-1, 0, 1):
        m = walls(L / 3, W, H)
        parts += [('wall_yellow_door', m['front'].transformed((k * L / 3, 0, 0))),
                  ('wall_yellow', m['back'].transformed((k * L / 3, 0, 0)))]
    m = walls(L, W, H)
    parts += [('wall_yellow', m['left']), ('wall_yellow', m['right'])]
    slab = box(L + 0.6, W + 3.0, 0.18, center=(0, 1.2, H + 0.09))
    for k in range(6):
        slab.add(box(0.25, 0.25, H, center=(-L / 2 + 0.3 + k * (L - 0.6) / 5, W / 2 + 2.2, H / 2)))
    parts += [('concrete', slab), water_tank(L / 2 - 1.5, -1.5, H + 0.18)]
    return parts, [((L, W + 2.4, H + 0.2), (0, 1.2, H / 2))]


def boat_hull(L, B, D, n=8):
    """Open country boat: pointed at both ends, with a rising sheer line."""
    m = Mesh()
    rows = []
    for i in range(n + 1):
        t = 2 * i / n - 1
        w = B / 2 * max(0.04, 1 - abs(t) ** 2.4)
        up = 0.45 * D * abs(t) ** 2.5
        x = L / 2 * t
        rows.append([m.vert((x, y, z), (i / n * 2, v)) for y, z, v in
                     ((-w, D + up, 0), (-w * 0.6, up, .3), (w * 0.6, up, .6), (w, D + up, 1))])
    for a, b in zip(rows, rows[1:]):
        for k in range(3):
            m.quad(a[k], b[k], b[k + 1], a[k + 1])
    m.orient_outward((0, 0, D * 0.6)).compute_normals()
    for x in (-L * 0.22, 0.0, L * 0.22):
        m.add(box(0.25, B * 0.9, 0.05, center=(x, 0, D * 0.8)))
    return m


def rescue_boat():
    """Orange inflatable of the disaster response force."""
    tube = Mesh()
    for s in (-1, 1):
        tube.add(frustum(0.24, 0.24, 3.0, segs=8).transformed((-1.7, s * 0.7, 0.3), (0, math.pi / 2, 0)))
        tube.add(frustum(0.24, 0.2, 1.1, segs=8).transformed((1.28, s * 0.7, 0.3), (0, math.pi / 2 - .12, -s * 0.65)))
    tube.add(frustum(0.22, 0.22, 1.4, segs=8).transformed((-1.5, 0.7, 0.3), (math.pi / 2, 0, 0)))
    return [(ORANGE, tube), (RUBBER, box(3.2, 1.2, 0.06, center=(0, 0, 0.2)).add(
        box(0.35, 0.3, 0.7, center=(-1.8, 0, 0.6))))], []


def rickshaw():
    wheels = Mesh()
    for x, y in ((1.0, 0), (-0.75, 0.55), (-0.75, -0.55)):
        wheels.add(frustum(0.22, 0.22, 0.12, segs=10).transformed((x, y + 0.06, 0.22), (math.pi / 2, 0, 0)))
    body = box(1.5, 1.25, 0.65, center=(-0.45, 0, 0.6)).add(box(0.9, 0.8, 0.7, center=(0.75, 0, 0.62)))
    top = box(1.9, 1.3, 0.12, center=(-0.2, 0, 1.68))
    frame = box(0.08, 1.25, 0.75, center=(-1.15, 0, 1.28)).add(box(0.05, 1.0, 0.6, center=(0.72, 0, 1.3)))
    return [(GREEN, body), (YELLOW, top), (BLACK, frame), (RUBBER, wheels)], [((2.6, 1.3, 1.7), (0, 0, 0.85))]


def bus():
    L, W, H = 9.0, 2.5, 2.5
    parts = [('bus', m.transformed((0, 0, 0.5))) for m in walls(L, W, H).values()]
    parts.append(('concrete', box(L, W, 0.08, center=(0, 0, H + 0.54))))
    rack = box(4.5, 2.0, 0.25, center=(-1.0, 0, H + 0.7))
    parts.append(('jute', rack))
    return parts, [((L, W, H + 0.6), (0, 0, (H + 0.6) / 2))]


def tent(tex, L=4.0, W=3.2, H=2.2):
    roof, gables = gable_roof(L, W, H, overhang=0.0, thickness=0.03)
    return [(tex, roof.add(gables))], [((L, W, H * 0.7), (0, 0, H * 0.35))]


def sandbags(seed):
    rng = random.Random(seed)
    m = Mesh()
    for layer, n in enumerate((6, 5, 4)):
        for k in range(n):
            m.add(box(0.62, 0.36, 0.2).transformed(((k - (n - 1) / 2) * 0.64, rng.uniform(-.06, .06), 0.1 + 0.19 * layer),
                                                   (0, 0, rng.uniform(-.12, .12))))
    return [('jute', m)], []


def haystack():
    m = frustum(1.4, 1.65, 1.5, segs=11, caps=(False, False), jitter=wobble(0.95, 1.05), seed=3)
    m.add(frustum(1.75, 0.12, 1.5, segs=11, caps=(False, True), jitter=wobble(0.95, 1.05), seed=4).transformed((0, 0, 1.45)))
    return [('straw', m)], [((2.6, 2.6, 2.6), (0, 0, 1.3))]


def planks(seed):
    rng = random.Random(seed)
    m = Mesh()
    for k in range(6):
        m.add(box(2.4, 0.2, 0.05).transformed((rng.uniform(-.9, .9), rng.uniform(-.9, .9), 0.03 + 0.02 * k),
                                              (0, rng.uniform(-.05, .05), rng.uniform(-1.5, 1.5))))
    return [('wood_planks', m)], []


def slabs(seed):
    rng = random.Random(seed)
    m = Mesh()
    for k in range(5):
        m.add(box(rng.uniform(2, 3.2), rng.uniform(1.4, 2.2), 0.22).transformed(
            (rng.uniform(-2.2, 2.2), rng.uniform(-2, 2), 0.3), (rng.uniform(-.4, .4), rng.uniform(-.35, .35), rng.uniform(0, 3))))
    return [('road', m)], []


def handpump():
    """Government-issue India Mark II hand pump on its concrete apron."""
    p = frustum(0.08, 0.08, 1.1, segs=7).add(box(0.2, 0.2, 0.25, center=(0, 0, 1.15)))
    p.add(box(1.0, 0.05, 0.05).transformed((-0.45, 0, 1.25), (0, -0.35, 0))).add(box(0.35, 0.06, 0.06, center=(0.2, 0, 0.8)))
    return [('concrete', box(1.8, 1.8, 0.08, center=(0, 0, 0.04))), ((0.1, 0.25, 0.45), p)], []


def pole(fallen=False):
    m = frustum(0.16, 0.1, 7.5, segs=6)
    for z in (6.6, 7.2):
        m.add(box(0.1, 1.5, 0.1, center=(0, 0, z)))
    if fallen:
        return [('concrete', m.transformed((0, 0, 0.1), (0, math.pi / 2 - 0.03, 0)))], []
    return [('concrete', m)], [((0.3, 0.3, 7.5), (0, 0, 3.75))]


def strip(points, half_widths, yaw):
    """A bent leaf: centre line in the XZ plane, drooping at the sides (two faces across)."""
    m = Mesh()
    rows = []
    n = len(points) - 1
    for i, ((x, z), w) in enumerate(zip(points, half_widths)):
        rows.append([m.vert((x, y, z - abs(y) * 0.45), (u, i / n)) for y, u in ((-w, 0), (0, .5), (w, 1))])
    for a, b in zip(rows, rows[1:]):
        for k in (0, 1):
            m.quad(a[k], b[k], b[k + 1], a[k + 1])
    m.orient_dir((0, 0, 1)).compute_normals()
    return m.transformed((0, 0, 0), (0, 0, yaw))


def palm(h, seed):
    rng = random.Random(seed)
    trunk, x, z, lean = Mesh(), 0.0, 0.0, rng.uniform(0.02, 0.16)
    for k in range(4):
        trunk.add(frustum(0.17 - 0.02 * k, 0.15 - 0.02 * k, h / 4 + 0.05, segs=6, caps=(False, False)).transformed((x, 0, z), (0, lean, 0)))
        x, z, lean = x + math.sin(lean) * h / 4, z + math.cos(lean) * h / 4, lean * 0.7
    crown = Mesh()
    for k in range(11):
        r, up = rng.uniform(2.1, 2.7), rng.uniform(0.2, 0.9)
        crown.add(strip([(0, 0), (r * .35, up * .8), (r * .7, up * .6), (r, -0.5 + up * .2)], [.1, .38, .34, .04],
                        k * 2 * math.pi / 11 + rng.uniform(-.2, .2)))
    nuts = Mesh()
    for k in range(4):
        nuts.add(blob(.13, .13, .16, nlat=3, nlon=5, amp=0).transformed((.22 * math.cos(k * 1.6), .22 * math.sin(k * 1.6), -.15)))
    return ([('bark', trunk), ('palm_leaf', crown.transformed((x, 0, z))), ('leaves', nuts.transformed((x, 0, z)))],
            [((0.4, 0.4, h), (x / 2, 0, h / 2))])


def banana(seed):
    rng = random.Random(seed)
    stem, crown = Mesh(), Mesh()
    for _ in range(3):
        px, py, h = rng.uniform(-.8, .8), rng.uniform(-.8, .8), rng.uniform(1.5, 2.3)
        stem.add(frustum(0.13, 0.09, h, segs=6, caps=(False, False)).transformed((px, py, 0)))
        for k in range(6):
            r = rng.uniform(1.0, 1.5)
            crown.add(strip([(0, 0), (r * .4, .6), (r * .8, .6), (r, .25)], [.08, .28, .26, .05],
                            k * 1.05 + rng.uniform(-.3, .3)).transformed((px, py, h)))
    return [('banana_leaf', stem.add(crown))], []


def mango(h, seed):
    """Dense, dark, rounded crown."""
    rng = random.Random(seed)
    trunk = frustum(0.04 * h, 0.028 * h, h * 0.5, segs=7, rings=1, caps=(False, False), seed=seed)
    crown = blob(h * .34, h * .33, h * .25, nlat=6, nlon=11, amp=0.16, seed=seed).transformed((0, 0, h * .68))
    for k in range(4):
        a = k * math.pi / 2 + rng.uniform(-.4, .4)
        crown.add(blob(h * .2, h * .2, h * .15, nlat=5, nlon=8, amp=0.2, seed=seed * 7 + k).transformed(
            (h * .22 * math.cos(a), h * .22 * math.sin(a), h * rng.uniform(.55, .7))))
    return [('bark', trunk), ('leaves', crown)], [((h * .5, h * .5, h * .9), (0, 0, h * .45))]


def bush(seed):
    m = Mesh()
    for k in range(3):
        m.add(blob(.7, .65, .5, nlat=4, nlon=8, amp=0.22, seed=seed + k, flatten_base=-.3).transformed(
            (.5 * math.cos(2.1 * k), .5 * math.sin(2.1 * k), .28)))
    return [('leaves', m)], []


def prefabs(seed):
    flat_box = lambda tex, L, W, H: ([(tex, box(L, W, H, center=(0, 0, H / 2)))], [((L, W, H), (0, 0, H / 2))])  # noqa: E731
    crates = box(1.2, 0.8, 0.8, center=(0, 0, 0.4)).add(box(1.0, 0.8, 0.6, center=(0.05, 0.05, 1.1)))
    return {
        'pucca_blue': pucca_house('blue'), 'pucca_pink': pucca_house('pink', 7.5, 6.0),
        'two_storey': pucca_house('yellow', 8.0, 6.5, floors=2), 'brick_house': brick_house(),
        'tin_house': gable_house('mud_wall', 'tin_sheet', 6.5, 4.8, 2.6, 1.1, 0.4),
        'hut': gable_house('mud_wall', 'thatch', 5.2, 4.0, 2.0, 1.9, 0.65),
        'hut_collapsed': hut_collapsed(seed + 1), 'temple': temple(), 'school': school(), 'bus': bus(),
        'rickshaw': rickshaw(), 'boat': ([('wood_planks', boat_hull(5.5, 1.4, 0.5))], []), 'rescue_boat': rescue_boat(),
        'haystack': haystack(), 'sandbags': sandbags(seed + 2), 'planks': planks(seed + 3), 'slabs': slabs(seed + 4),
        'handpump': handpump(), 'pole': pole(), 'pole_fallen': pole(True),
        'tent_blue': tent('tarp_blue'), 'tent_orange': tent('tarp_orange'),
        'shelter_blue': tent('tarp_blue', 3.0, 2.2, 1.5), 'shelter_orange': tent('tarp_orange', 3.0, 2.2, 1.5),
        'crates': ([('wood_planks', crates)], [((1.2, 0.8, 1.4), (0, 0, 0.7))]),
        'helipad': flat_box('helipad', 6, 6, 0.04),
        'palm_a': palm(8.5, seed + 5), 'palm_b': palm(7.0, seed + 6), 'banana': banana(seed + 7),
        'mango': mango(6.5, seed + 8), 'bush': bush(seed + 9),
    }


def build_medkit(name):
    sx, sy, sz, mass = 0.09, 0.08, 0.07, 0.15
    ixx = mass / 12 * (sy * sy + sz * sz)
    iyy = mass / 12 * (sx * sx + sz * sz)
    izz = mass / 12 * (sx * sx + sy * sy)
    d = os.path.join(MODELS, name)
    os.makedirs(os.path.join(d, 'meshes'), exist_ok=True)
    box(sx, sy, sz).write_obj(os.path.join(d, 'meshes', 'box.obj'))
    sdf = """<?xml version="1.0"?>
<sdf version="1.9">
  <model name="{name}">
    <!-- Medical supply package. Starts attached to the UAV through a
         DetachableJoint (declared in the x500_relief model) and falls under
         gravity once the joint is released. -->
    <link name="link">
      <inertial>
        <mass>{mass}</mass>
        <inertia><ixx>{ixx:.6g}</ixx><iyy>{iyy:.6g}</iyy><izz>{izz:.6g}</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia>
      </inertial>
      <visual name="visual">
        <geometry><mesh><uri>model://{name}/meshes/box.obj</uri></mesh></geometry>
        {mat}
      </visual>
      <collision name="collision">
        <geometry><box><size>{sx} {sy} {sz}</size></box></geometry>
        <surface>
          <friction><ode><mu>1.0</mu><mu2>1.0</mu2></ode></friction>
          <bounce><restitution_coefficient>0.05</restitution_coefficient></bounce>
        </surface>
      </collision>
    </link>
    <plugin filename="gz-sim-odometry-publisher-system" name="gz::sim::systems::OdometryPublisher">
      <dimensions>3</dimensions>
      <odom_publish_frequency>20</odom_publish_frequency>
      <odom_frame>world</odom_frame>
      <robot_base_frame>{name}</robot_base_frame>
    </plugin>
  </model>
</sdf>
""".format(name=name, mass=mass, ixx=ixx, iyy=iyy, izz=izz, sx=sx, sy=sy, sz=sz,
           mat=material_xml('medkit', roughness=0.6))
    with open(os.path.join(d, 'model.sdf'), 'w') as f:
        f.write(sdf)
    write_model_config(d, name, 'Medical supply package (0.15 kg) for air drop')


# =============================================================================
# Terrain
# =============================================================================
def seg_dist(px, py, pts):
    best = 1e9
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        dx, dy = x1 - x0, y1 - y0
        t = max(0.0, min(1.0, ((px - x0) * dx + (py - y0) * dy) / (dx * dx + dy * dy)))
        best = min(best, math.hypot(px - (x0 + t * dx), py - (y0 + t * dy)))
    return best


def wiggle(x, y):
    """Smooth pseudo-noise in about [-1, 1] that makes shorelines irregular."""
    return (math.sin(0.31 * x + 1.7 * math.sin(0.13 * y)) + math.sin(0.37 * y + 1.3 * math.sin(0.17 * x) + 2.0)
            + 0.6 * math.sin(0.83 * x + 0.71 * y) + 0.4 * math.sin(1.3 * x - 1.1 * y + 1.0)) / 3.0


def land(x, y):
    """Metres inside the (irregular) shoreline; negative in the water."""
    d = max(r - math.hypot(x - cx, y - cy) for cx, cy, r in LAND)
    d = max(d, 5.2 - seg_dist(x, y, EMBANKMENT), 3.6 - seg_dist(x, y, LANE))
    breach = abs(x - sum(BREACH) / 2) - (BREACH[1] - BREACH[0]) / 2
    if -24 < y < -4:
        d = min(d, breach)
    return d + 1.3 * wiggle(x, y)


def ground_z(d):
    return max(-0.9, min(0.0, 0.22 * (d - 0.6)))


def clip(poly, level, above):
    """Part of a convex polygon [(x, y, d)] with d >= level (above) or d <= level."""
    out = []
    for a, b in zip(poly, poly[1:] + poly[:1]):
        ina, inb = (a[2] >= level) == above, (b[2] >= level) == above
        if ina:
            out.append(a)
        if ina != inb:
            t = (level - a[2]) / (b[2] - a[2])
            out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), level))
    return out


def build_terrain(scene, cell=2.5, tile=8.0):
    """Grass on high ground, a band of mud along the shore, flood water everywhere else."""
    x0, x1, y0, y1 = EXTENT
    nx, ny = int((x1 - x0) / cell), int((y1 - y0) / cell)
    P = [[(x0 + i * cell, y0 + j * cell, land(x0 + i * cell, y0 + j * cell)) for j in range(ny + 1)] for i in range(nx + 1)]
    grass, mud = Mesh(), Mesh()

    def emit(m, poly):
        if len(poly) < 3:
            return
        idx = [m.vert((x, y, ground_z(d)), (x / tile, y / tile)) for x, y, d in poly]
        for k in range(1, len(idx) - 1):
            m.tri(idx[0], idx[k], idx[k + 1])
    for i in range(nx):
        for j in range(ny):
            q = [P[i][j], P[i + 1][j], P[i + 1][j + 1], P[i][j + 1]]
            if min(p[2] for p in q) > 1.8:
                emit(grass, q)
                continue
            for tri in ([q[0], q[1], q[2]], [q[0], q[2], q[3]]):
                emit(grass, clip(tri, 1.8, True))
                low = clip(tri, 1.8, False)
                emit(mud, clip(low, -1.4, True) if low else [])     # deeper ground is hidden by the water
    for tex, m in (('monsoon_grass', grass), ('ground_mud', mud)):
        scene.add(tex, m.orient_dir((0, 0, 1)).compute_normals(weld=True))
    water = Mesh()
    R, step = 400.0, 100.0
    n = int(2 * R / step)
    for i in range(n):
        for j in range(n):
            a, b = -R + i * step + 30, -R + j * step
            idx = [water.vert((a + u * step, b + v * step, WATER_Z), ((a + u * step) / 15, (b + v * step) / 15))
                   for u, v in ((0, 0), (1, 0), (1, 1), (0, 1))]
            water.quad(*idx)
    scene.add('flood_water', water.compute_normals())


def ribbon(pts, width, z, uv_len, skip=None):
    m = Mesh()
    s = 0.0
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        L = math.hypot(x1 - x0, y1 - y0)
        ux, uy = (x1 - x0) / L, (y1 - y0) / L
        n = max(1, round(L / 3.0))
        for k in range(n):
            a, b = L * k / n, L * (k + 1) / n
            if not (skip and skip[0] - 1 < x0 + ux * (a + b) / 2 < skip[1] + 1):
                idx = [m.vert((x0 + ux * t - uy * w, y0 + uy * t + ux * w, z), ((s + t) / uv_len, w / width + .5))
                       for t, w in ((a, -width / 2), (b, -width / 2), (b, width / 2), (a, width / 2))]
                m.quad(*idx)
        s += L
    return m.orient_dir((0, 0, 1)).compute_normals()


def build_fields(scene, seed):
    rng = random.Random(seed)
    for x0, y0, x1, y1 in PADDY:
        m = Mesh()
        m.quad(*[m.vert((x, y, WATER_Z + 0.05), (x / 4, y / 4)) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))])
        scene.add('paddy', m.compute_normals())
        for cx, cy, sx, sy in (((x0 + x1) / 2, y0, x1 - x0, .5), ((x0 + x1) / 2, y1, x1 - x0, .5),
                               (x0, (y0 + y1) / 2, .5, y1 - y0), (x1, (y0 + y1) / 2, .5, y1 - y0)):
            scene.add('ground_mud', box(sx, sy, 0.3, center=(cx, cy, WATER_Z)))     # bunds between the fields
    n = 0
    while n < 16:                                                                   # drifting water hyacinth
        x, y, r = rng.uniform(5, 95), rng.uniform(-45, 45), rng.uniform(0.8, 2.4)
        if land(x, y) > -3.5 or any(a - 3 < x < c + 3 and b - 3 < y < d + 3 for a, b, c, d in PADDY):
            continue
        pts = [(x + r * rng.uniform(.7, 1.2) * math.cos(a * math.pi / 6), y + r * rng.uniform(.7, 1.2) * math.sin(a * math.pi / 6))
               for a in range(12)]
        scene.add('hyacinth', disc(pts, z=WATER_Z + 0.06))
        n += 1


def scatter_outer(seed):
    """Trees on the islands around the search area (a green horizon for the 3D view)."""
    rng = random.Random(seed)
    xa0, xa1, ya0, ya1 = SEARCH_AREA
    out = []
    tries = 0
    while len(out) < 34 and tries < 20000:
        tries += 1
        x, y = rng.uniform(EXTENT[0] + 3, EXTENT[1] - 3), rng.uniform(EXTENT[2] + 3, EXTENT[3] - 3)
        if xa0 - 6 < x < xa1 + 6 and ya0 - 6 < y < ya1 + 6 or math.hypot(x + 8, y) < 21 or land(x, y) < 1.0:
            continue
        if seg_dist(x, y, EMBANKMENT) < 3.8 or any(math.hypot(x - b[1], y - b[2]) < (11 if b[0] == 'school' else 6.5)
                                                    for b in BUILDINGS):
            continue
        if any(math.hypot(x - o[1], y - o[2]) < 4.0 for o in out):
            continue
        out.append((rng.choice(('palm_a', 'palm_b', 'palm_a', 'mango', 'banana', 'bush')), x, y))
    return out


# =============================================================================
# World
# =============================================================================
def include(uri, name, pose):
    return ('    <include>\n      <uri>%s</uri>\n      <name>%s</name>\n      <pose>%s</pose>\n    </include>\n'
            % (uri, name, f3(pose)))


def check_layout():
    """Survivors and their drop points must be on dry, open ground."""
    home = UAV_POSE[:2]
    for sid, _m, x, y, _yaw in SURVIVORS:
        d = math.hypot(home[0] - x, home[1] - y)
        dx, dy = x + 1.5 * (home[0] - x) / d, y + 1.5 * (home[1] - y) / d
        if min(land(x, y), land(dx, dy)) < 1.0:
            raise SystemExit('survivor %d or its drop point is in the water' % sid)
        for p in BUILDINGS + PROPS + [v + (0, 0) for v in VEGETATION]:
            need = 5.5 if p in BUILDINGS else 3.0
            if math.hypot(p[1] - x, p[2] - y) < need:
                raise SystemExit('survivor %d is too close to %s at (%g, %g)' % (sid, p[0], p[1], p[2]))


def build_scenery(seed):
    scene = Scene()
    build_terrain(scene)
    scene.add('road', ribbon(EMBANKMENT, 3.8, 0.03, 5.0, skip=BREACH))
    scene.add('brick', ribbon(LANE, 2.4, 0.025, 2.4))
    build_fields(scene, seed + 20)
    pre = prefabs(seed)
    rng = random.Random(seed + 21)
    for name, x, y, z, yaw in BUILDINGS + PROPS:
        scene.place(pre[name], x, y, z, yaw)
    for name, x, y in VEGETATION + scatter_outer(seed + 22):
        scene.place(pre[name], x, y, min(0.0, ground_z(land(x, y))), rng.uniform(0, 2 * math.pi))
    return scene


def write_world():
    parts = [include('model://' + SCENERY, 'village', (0, 0, 0, 0, 0, 0))]
    for (sid, model, x, y, yaw) in SURVIVORS:
        parts.append(include('model://' + model, 'survivor_%d' % sid, (x, y, 0, 0, 0, yaw)))
    ux, uy, uz = UAV_POSE
    # Packages first, so the UAV's DetachableJoints find them on the first update.
    parts.append('    <!-- Medical packages: attached to the UAV payload bays by DetachableJoint at start-up. -->\n')
    for k, bx in enumerate(BAY_OFFSETS_X):
        parts.append(include('model://medkit', 'medkit_%d' % (k + 1),
                             (ux + bx, uy, uz + BASE_LINK_Z + BAY_Z, 0, 0, 0)))
    parts.append('    <!-- Disaster-relief quadcopter. PX4 SITL attaches to it (PX4_GZ_MODEL_NAME). -->\n')
    parts.append(include('model://x500_relief', UAV_NAME, (ux, uy, uz, 0, 0, 0)))

    world = """<?xml version="1.0" ?>
<!-- GENERATED by tools/generate_environment.py: edit the generator, not this file. -->
<sdf version="1.9">
  <world name="{world}">
    <physics name="4ms" type="ignored">
      <max_step_size>0.004</max_step_size>
      <real_time_factor>1.0</real_time_factor>
      <real_time_update_rate>250</real_time_update_rate>
    </physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster">
      <dynamic_pose_hertz>30</dynamic_pose_hertz>
      <state_hertz>30</state_hertz>
    </plugin>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>
    <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"/>
    <plugin filename="gz-sim-air-pressure-system" name="gz::sim::systems::AirPressure"/>
    <plugin filename="gz-sim-magnetometer-system" name="gz::sim::systems::Magnetometer"/>
    <plugin filename="gz-sim-navsat-system" name="gz::sim::systems::NavSat"/>

    <gravity>0 0 -9.8</gravity>
    <magnetic_field>6e-06 2.3e-05 -4.2e-05</magnetic_field>
    <atmosphere type="adiabatic"/>
    <!-- Overcast monsoon light: grey sky, strong ambient, soft sun. -->
    <scene>
      <ambient>0.62 0.63 0.64 1</ambient>
      <background>0.66 0.70 0.72 1</background>
      <shadows>true</shadows>
      <grid>false</grid>
    </scene>
    <light type="directional" name="sun">
      <cast_shadows>true</cast_shadows>
      <pose>0 0 200 0 0 0</pose>
      <diffuse>0.82 0.80 0.75 1</diffuse>
      <specular>0.2 0.2 0.2 1</specular>
      <intensity>1.0</intensity>
      <direction>-0.35 0.25 -0.9</direction>
    </light>
    <spherical_coordinates>
      <surface_model>EARTH_WGS84</surface_model>
      <world_frame_orientation>ENU</world_frame_orientation>
      <latitude_deg>{lat}</latitude_deg>
      <longitude_deg>{lon}</longitude_deg>
      <elevation>{alt}</elevation>
      <heading_deg>0</heading_deg>
    </spherical_coordinates>

{parts}  </world>
</sdf>
""".format(world=WORLD_NAME, lat=ORIGIN_LAT, lon=ORIGIN_LON, alt=ORIGIN_ALT, parts=''.join(parts))
    os.makedirs(WORLDS, exist_ok=True)
    with open(os.path.join(WORLDS, WORLD_NAME + '.sdf'), 'w') as f:
        f.write(world)


def enu_to_geo(x_east, y_north):
    """Azimuthal-equidistant projection (same as PX4 map_projection) around the world origin."""
    R = 6371000.0
    lat0, lon0 = math.radians(ORIGIN_LAT), math.radians(ORIGIN_LON)
    xr, yr = y_north / R, x_east / R
    c = math.hypot(xr, yr)
    if c < 1e-12:
        return ORIGIN_LAT, ORIGIN_LON
    sc, cc = math.sin(c), math.cos(c)
    lat = math.asin(cc * math.sin(lat0) + xr * sc * math.cos(lat0) / c)
    lon = lon0 + math.atan2(yr * sc, c * math.cos(lat0) * cc - xr * math.sin(lat0) * sc)
    return math.degrees(lat), math.degrees(lon)


def write_ground_truth():
    os.makedirs(CONFIG, exist_ok=True)
    lines = ['# GENERATED by tools/generate_environment.py -- ground truth used only for',
             '# evaluating detection / geotagging / delivery accuracy (never by the mission logic).',
             'world: %s' % WORLD_NAME,
             'origin: {lat: %.7f, lon: %.7f, alt: %.1f}' % (ORIGIN_LAT, ORIGIN_LON, ORIGIN_ALT),
             'survivors:']
    for sid, model, x, y, _yaw in SURVIVORS:
        lat, lon = enu_to_geo(x, y)
        lines.append('  - {id: %d, model: "%s", x: %.2f, y: %.2f, lat: %.7f, lon: %.7f}' % (sid, model, x, y, lat, lon))
    with open(os.path.join(CONFIG, 'survivors_ground_truth.yaml'), 'w') as f:
        f.write('\n'.join(lines) + '\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--skip-textures', action='store_true', help='reuse existing PNG textures')
    args = ap.parse_args()

    t0 = time.time()
    check_layout()
    texdir = os.path.join(MODELS, 'relief_materials', 'textures')
    if not args.skip_textures:
        shutil.rmtree(texdir, ignore_errors=True)
        os.makedirs(texdir)
        for name, fn in T.ALL_TEXTURES().items():
            fn().save(os.path.join(texdir, name + '.png'))
        print('  %d textures in %.1fs' % (len(T.ALL_TEXTURES()), time.time() - t0))
    build_medkit('medkit')
    scene = build_scenery(args.seed)
    draws, tris = scene.write(SCENERY)
    write_world()
    write_ground_truth()
    print('Baked %d objects into %d draw calls, %d triangles, %d collision boxes; %d survivors; %.1fs'
          % (scene.placed, draws, tris, len(scene.cols), len(SURVIVORS), time.time() - t0))


if __name__ == '__main__':
    main()
