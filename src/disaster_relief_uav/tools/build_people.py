#!/usr/bin/env python3
"""Build the light-weight survivor models (models/villager_*) from Gazebo Fuel people.

The Fuel people have up to 35k triangles, ~10 materials and 2048 px textures each, far more than a
camera 15 m above can resolve. This tool simplifies each one to a few thousand triangles with a single
small texture atlas (= one draw call), and recolours the clothes.

    python3 tools/build_people.py        # needs numpy, Pillow and the Fuel models in ~/.gz/fuel

Only needed to change the people: the results are part of the package.
"""
import glob
import math
import os
import shutil
import sys
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from procgen.meshes import Mesh  # noqa: E402

MODELS = os.path.join(os.path.dirname(HERE), 'models')
FUEL = os.path.expanduser('~/.gz/fuel/fuel.gazebosim.org/openrobotics/models')
NS = {'c': 'http://www.collada.org/2005/11/COLLADASchema'}
CELL = 0.025                              # simplification grid [m]
TILE = 128                                # atlas tile [px]
SKIP = ('eye', 'teeth', 'tongue', 'lash', 'brow', 'bodymaterial')
SKIN = (0.66, 0.50, 0.40)                 # multiplied with the (light) source skin texture

# name: (fuel model, {material keyword: colour the cloth is dyed in})
PEOPLE = {
    'villager_man_white': ('standing person', {'shirt': 'ece8da', 'jeans': 'd8d2c0'}),
    'villager_man_blue': ('walking person', {'shirt': '3f6fa8', 'jeans': '6a5a48'}),
    'villager_man_orange': ('standing person', {'shirt': 'd9772b', 'jeans': 'e2dccb'}),
    'villager_woman_red': ('casual female', {'suit01': 'b3202e', 'suit02': 'c9922e'}),
    'villager_woman_green': ('casual female', {'suit01': '2f8a4c', 'suit02': 'd9b63a'}),
    'villager_sitting': ('rescue randy sitting', {}),
}


def floats(e):
    return np.array(e.text.split(), float)


def load_dae(path):
    """[(material, texture path or None, diffuse rgb, positions Nx3x3, uvs Nx3x2)], in metres."""
    root = ET.parse(path).getroot()
    unit = root.find('.//c:asset/c:unit', NS)
    scale = float(unit.get('meter', 1)) if unit is not None else 1.0
    by_id = {e.get('id'): e for e in root.iter() if e.get('id')}
    images = {i.get('id'): i.find('.//c:init_from', NS).text.strip() for i in root.findall('.//c:image', NS)}
    out = []

    def material(mat):
        eff = by_id[by_id[mat].find('c:instance_effect', NS).get('url')[1:]]
        diff = eff.find('.//c:diffuse', NS)
        tex = diff.find('c:texture', NS) if diff is not None else None
        if tex is not None:
            params = {p.get('sid'): p for p in eff.findall('.//c:newparam', NS)}
            ref = tex.get('texture')
            if ref in params:
                ref = params[ref].find('.//c:source', NS).text.strip()
                ref = params[ref].find('.//c:init_from', NS).text.strip()
            f = os.path.normpath(os.path.join(os.path.dirname(path), images[ref].replace('%20', ' ')))
            if not os.path.exists(f):
                hits = glob.glob(os.path.join(os.path.dirname(path), '..', '**', os.path.basename(f)), recursive=True)
                f = hits[0] if hits else None
            return f, (1, 1, 1)
        col = diff.find('c:color', NS) if diff is not None else None
        return None, tuple(floats(col)[:3]) if col is not None else (.7, .7, .7)

    def source(ref):
        s = by_id[ref[1:]]
        a = s.find('c:technique_common/c:accessor', NS)
        return floats(s.find('c:float_array', NS)).reshape(-1, int(a.get('stride', 1)))

    def visit(node, M):
        m = node.find('c:matrix', NS)
        if m is not None:
            M = M @ floats(m).reshape(4, 4)
        for ig in node.findall('c:instance_geometry', NS):
            binds = {b.get('symbol'): b.get('target')[1:] for b in ig.findall('.//c:instance_material', NS)}
            mesh = by_id[ig.get('url')[1:]].find('c:mesh', NS)
            verts = source(mesh.find('c:vertices/c:input[@semantic="POSITION"]', NS).get('source'))
            for kind in ('triangles', 'polylist'):
                for prim in mesh.findall('c:' + kind, NS):
                    inp = {i.get('semantic'): i for i in prim.findall('c:input', NS)}
                    stride = 1 + max(int(i.get('offset')) for i in prim.findall('c:input', NS))
                    idx = np.array(prim.find('c:p', NS).text.split(), int).reshape(-1, stride)
                    if kind == 'polylist':
                        tri, k = [], 0
                        for n in map(int, prim.find('c:vcount', NS).text.split()):
                            tri += [(k, k + j, k + j + 1) for j in range(1, n - 1)]
                            k += n
                        idx = idx[np.array(tri).ravel()]
                    pos = verts[idx[:, int(inp['VERTEX'].get('offset'))]]
                    uv = source(inp['TEXCOORD'].get('source'))[idx[:, int(inp['TEXCOORD'].get('offset'))], :2]
                    pos = (np.c_[pos, np.ones(len(pos))] @ M.T)[:, :3] * scale
                    sym = prim.get('material')
                    out.append((sym,) + material(binds.get(sym, sym)) + (pos.reshape(-1, 3, 3), uv.reshape(-1, 3, 2)))
        for ch in node.findall('c:node', NS):
            visit(ch, M)
    for n in root.findall('.//c:visual_scene/c:node', NS):
        visit(n, np.eye(4))
    return out


def dye(img, colour, uv):
    """Recolour cloth, keeping its folds (luminance relative to the part of the texture in use)."""
    a = np.asarray(img, float) / 255
    lum = a.mean(axis=2, keepdims=True)
    n = img.size[0] - 1
    used = lum[((1 - uv[..., 1].ravel() % 1) * n).astype(int), (uv[..., 0].ravel() % 1 * n).astype(int)]
    lum = np.clip(0.95 + 0.9 * (lum - np.median(used)), 0.4, 1.15)
    rgb = np.array([int(colour[i:i + 2], 16) for i in (0, 2, 4)]) / 255
    return Image.fromarray((np.clip(lum * rgb, 0, 1) * 255).astype('uint8'))


def build(name, fuel, dyes):
    dae = sorted(glob.glob(os.path.join(FUEL, fuel, '*', 'meshes', '*.dae')))
    if not dae:
        sys.exit('Fuel model "%s" not found in %s (see setup/install_dependencies.sh)' % (fuel, FUEL))
    prims = [p for p in load_dae(dae[-1]) if not any(s in p[0].lower() for s in SKIP)]
    src = sum(len(p[3]) for p in prims)
    allp = np.concatenate([p[3].reshape(-1, 3) for p in prims])
    lo, hi = allp.min(0), allp.max(0)
    shift = np.array([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]])
    tile = 512 if len(prims) == 1 else TILE
    cols = math.ceil(math.sqrt(len(prims)))
    rows = math.ceil(len(prims) / cols)
    atlas = Image.new('RGB', (cols * tile, rows * tile))
    mesh = Mesh()
    cells, verts = {}, {}
    faces = set()
    for k, (mat, tex, diffuse, pos, uv) in enumerate(prims):
        img = Image.open(tex).convert('RGBA') if tex else Image.new('RGBA', (8, 8), tuple(int(255 * c) for c in diffuse) + (255,))
        bg = Image.new('RGBA', img.size, (25, 20, 18, 255))
        img = Image.alpha_composite(bg, img).convert('RGB').resize((tile, tile), Image.LANCZOS)
        low = mat.lower()
        for key, colour in dyes.items():
            if key in low:
                img = dye(img, colour, uv)
        if any(s in low for s in ('body', 'skin', 'caucasian', 'male02', 'young', 'low_poly')) and not any(d in low for d in dyes):
            img = Image.fromarray((np.asarray(img, float) * SKIN).clip(0, 255).astype('uint8'))
        cx, cy = k % cols, k // cols
        atlas.paste(img, (cx * tile, cy * tile))
        uv = np.clip(uv % 1.0 if uv.max() > 1.001 or uv.min() < -0.001 else uv, 0.01, 0.99)
        P = (pos + shift).reshape(-1, 3)
        T = uv.reshape(-1, 2)
        ids = []
        for p, t in zip(P, T):
            c = (k,) + tuple(np.floor(p / CELL).astype(int))
            s = cells.setdefault(c, [np.zeros(3), 0])
            s[0] += p
            s[1] += 1
            key = (c, int(t[0] * 8), int(t[1] * 8))       # one vertex per texture island: no smearing
            if key not in verts:
                verts[key] = (len(verts), c, ((cx + t[0]) / cols, 1 - (cy + 1 - t[1]) / rows))
            ids.append((verts[key][0], c))
        for a, b, c in zip(ids[0::3], ids[1::3], ids[2::3]):
            if len({a[1], b[1], c[1]}) == 3:
                f = (a[0], b[0], c[0])
                j = f.index(min(f))
                faces.add(f[j:] + f[:j])
    for _i, c, t in sorted(verts.values(), key=lambda v: v[0]):
        mesh.vert(cells[c][0] / cells[c][1], t)
    mesh.F = sorted(faces)
    mesh.compute_normals(weld=True)
    d = os.path.join(MODELS, name)
    os.makedirs(os.path.join(d, 'meshes'), exist_ok=True)
    shutil.rmtree(os.path.join(d, 'meshes'))
    os.makedirs(os.path.join(d, 'meshes'))
    # Unique file names: Gazebo caches textures by base name, so a shared 'person.png' would dress everyone alike.
    mesh.write_obj(os.path.join(d, 'meshes', name + '.obj'), 'simplified from the Gazebo Fuel model "%s"' % fuel)
    atlas.save(os.path.join(d, 'meshes', name + '.png'), optimize=True)
    size = hi - lo
    with open(os.path.join(d, 'model.sdf'), 'w') as f:
        f.write("""<?xml version="1.0"?>
<sdf version="1.9">
<model name="{n}">
  <static>true</static>
  <link name="link">
    <visual name="visual"><geometry><mesh><uri>model://{n}/meshes/{n}.obj</uri></mesh></geometry>
      <material><ambient>1 1 1 1</ambient><diffuse>1 1 1 1</diffuse><specular>0.05 0.05 0.05 1</specular><double_sided>true</double_sided>
        <pbr><metal><albedo_map>model://{n}/meshes/{n}.png</albedo_map><roughness>0.9</roughness><metalness>0</metalness></metal></pbr></material></visual>
    <collision name="body"><pose>0 0 {hz:.3f} 0 0 0</pose><geometry><box><size>{x:.3f} {y:.3f} {z:.3f}</size></box></geometry></collision>
  </link>
</model>
</sdf>
""".format(n=name, x=size[0] * .8, y=size[1] * .8, z=size[2], hz=size[2] / 2))
    with open(os.path.join(d, 'model.config'), 'w') as f:
        f.write('<?xml version="1.0"?>\n<model>\n  <name>%s</name>\n  <version>1.0</version>\n  <sdf version="1.9">model.sdf'
                '</sdf>\n  <author><name>derived by tools/build_people.py from Gazebo Fuel: OpenRobotics/%s</name></author>\n'
                '  <description>Flood survivor (simplified)</description>\n</model>\n' % (name, fuel))
    print('%-22s %6d -> %5d triangles, atlas %dx%d, size %.2f x %.2f x %.2f m, materials %s'
          % (name, src, len(mesh.F), *atlas.size, *size, [p[0][:22] for p in prims]))


if __name__ == '__main__':
    for n, (fuel_model, colours) in PEOPLE.items():
        build(n, fuel_model, colours)
