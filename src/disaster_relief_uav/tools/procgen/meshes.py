"""Tiny mesh toolkit: low-poly primitives with UVs, outward-facing triangles,
smooth/flat normals, rigid transforms and Wavefront OBJ export (Z-up)."""
import math
import random


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _norm(a):
    n = math.sqrt(_dot(a, a))
    return (0.0, 0.0, 1.0) if n < 1e-12 else (a[0] / n, a[1] / n, a[2] / n)


def rpy_matrix(roll, pitch, yaw):
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return ((cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
            (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
            (-sp, cp * sr, cp * cr))


def _mul(m, v):
    return (m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2])


class Mesh:
    def __init__(self):
        self.P = []   # positions
        self.T = []   # uvs
        self.N = []   # normals
        self.F = []   # triangles (index triples)

    # -- construction ----------------------------------------------------
    def vert(self, p, uv):
        self.P.append(tuple(p))
        self.T.append(tuple(uv))
        self.N.append((0.0, 0.0, 1.0))
        return len(self.P) - 1

    def tri(self, a, b, c):
        self.F.append((a, b, c))

    def quad(self, a, b, c, d):
        self.F.append((a, b, c))
        self.F.append((a, c, d))

    def orient_outward(self, center):
        """Flip triangles so their normals point away from an interior point."""
        out = []
        for a, b, c in self.F:
            n = _cross(_sub(self.P[b], self.P[a]), _sub(self.P[c], self.P[a]))
            mid = tuple((self.P[a][k] + self.P[b][k] + self.P[c][k]) / 3.0 for k in range(3))
            out.append((a, c, b) if _dot(n, _sub(mid, center)) < 0 else (a, b, c))
        self.F = out
        return self

    def orient_dir(self, direction):
        """Flip triangles so their normals have a positive component along ``direction``."""
        out = []
        for a, b, c in self.F:
            n = _cross(_sub(self.P[b], self.P[a]), _sub(self.P[c], self.P[a]))
            out.append((a, c, b) if _dot(n, direction) < 0 else (a, b, c))
        self.F = out
        return self

    def compute_normals(self, weld=False):
        """weld=False: smooth over shared indices; weld=True: smooth over equal positions."""
        acc = {}
        key = (lambda i: (round(self.P[i][0], 4), round(self.P[i][1], 4), round(self.P[i][2], 4))) \
            if weld else (lambda i: i)
        for a, b, c in self.F:
            n = _cross(_sub(self.P[b], self.P[a]), _sub(self.P[c], self.P[a]))
            for i in (a, b, c):
                k = key(i)
                s = acc.get(k, (0.0, 0.0, 0.0))
                acc[k] = (s[0] + n[0], s[1] + n[1], s[2] + n[2])
        self.N = [_norm(acc.get(key(i), (0.0, 0.0, 1.0))) for i in range(len(self.P))]
        return self

    def transformed(self, xyz=(0, 0, 0), rpy=(0, 0, 0), scale=(1, 1, 1)):
        m = rpy_matrix(*rpy)
        out = Mesh()
        out.P = [tuple(a + b for a, b in zip(_mul(m, (p[0] * scale[0], p[1] * scale[1], p[2] * scale[2])), xyz))
                 for p in self.P]
        out.N = [_norm(_mul(m, (n[0] / scale[0], n[1] / scale[1], n[2] / scale[2]))) for n in self.N]
        out.T = list(self.T)
        out.F = list(self.F)
        return out

    def add(self, other):
        off = len(self.P)
        self.P += other.P
        self.T += other.T
        self.N += other.N
        self.F += [(a + off, b + off, c + off) for a, b, c in other.F]
        return self

    # -- export ------------------------------------------------------------
    def write_obj(self, path, comment='procedurally generated'):
        lines = ['# ' + comment, '# Z-up, metres. vertices=%d triangles=%d' % (len(self.P), len(self.F))]
        lines += ['v %.4f %.4f %.4f' % p for p in self.P]
        lines += ['vt %.4f %.4f' % t for t in self.T]
        lines += ['vn %.4f %.4f %.4f' % n for n in self.N]
        lines.append('s off')
        lines += ['f %d/%d/%d %d/%d/%d %d/%d/%d' % (a + 1, a + 1, a + 1, b + 1, b + 1, b + 1, c + 1, c + 1, c + 1)
                  for a, b, c in self.F]
        with open(path, 'w') as f:
            f.write('\n'.join(lines) + '\n')

    def bounds(self):
        xs, ys, zs = zip(*self.P)
        return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))


# =========================================================================
# Primitives. Each returns a self-contained Mesh with normals computed.
# =========================================================================
def box(sx, sy, sz, center=(0, 0, 0), uv_scale=None):
    """Axis aligned box, flat shaded, UV 0..1 per face (or metres*uv_scale)."""
    m = Mesh()
    hx, hy, hz = sx / 2, sy / 2, sz / 2
    faces = [((1, 0, 0), (0, 1, 0), (0, 0, 1), sy, sz), ((-1, 0, 0), (0, -1, 0), (0, 0, 1), sy, sz),
             ((0, 1, 0), (-1, 0, 0), (0, 0, 1), sx, sz), ((0, -1, 0), (1, 0, 0), (0, 0, 1), sx, sz),
             ((0, 0, 1), (1, 0, 0), (0, 1, 0), sx, sy), ((0, 0, -1), (1, 0, 0), (0, -1, 0), sx, sy)]
    for n, u, v, lu, lv in faces:
        c = (center[0] + n[0] * hx, center[1] + n[1] * hy, center[2] + n[2] * hz)
        eu = (u[0] * hx, u[1] * hy, u[2] * hz)
        ev = (v[0] * hx, v[1] * hy, v[2] * hz)
        su = lu * uv_scale if uv_scale else 1.0
        sv = lv * uv_scale if uv_scale else 1.0
        idx = []
        for du, dv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            p = (c[0] + du * eu[0] + dv * ev[0], c[1] + du * eu[1] + dv * ev[1], c[2] + du * eu[2] + dv * ev[2])
            idx.append(m.vert(p, ((du + 1) / 2 * su, (dv + 1) / 2 * sv)))
        m.quad(*idx)
    return m.orient_outward(center).compute_normals()


def frustum(r0, r1, h, segs=10, rings=1, caps=(True, True), jitter=None, v_scale=1.0, seed=0):
    """Truncated cone along +Z from z=0 (radius r0) to z=h (radius r1).
    ``jitter(theta, t, rng) -> radial multiplier`` adds organic irregularity."""
    rng = random.Random(seed)
    m = Mesh()
    jit = {}
    grid = []
    for i in range(rings + 1):
        t = i / rings
        row = []
        for j in range(segs + 1):
            th = 2 * math.pi * j / segs
            jj = j % segs
            if jitter is not None:
                if (i, jj) not in jit:
                    jit[(i, jj)] = jitter(th, t, rng)
                k = jit[(i, jj)]
            else:
                k = 1.0
            r = (r0 + (r1 - r0) * t) * k
            row.append(m.vert((r * math.cos(th), r * math.sin(th), h * t), (j / segs, t * v_scale)))
        grid.append(row)
    for i in range(rings):
        for j in range(segs):
            m.quad(grid[i][j], grid[i][j + 1], grid[i + 1][j + 1], grid[i + 1][j])
    for cap, z, ring in ((caps[0], 0.0, grid[0]), (caps[1], h, grid[-1])):
        if not cap:
            continue
        c = m.vert((0, 0, z), (0.5, 0.5))
        for j in range(segs):
            m.tri(c, ring[j], ring[j + 1])
    m.orient_outward((0, 0, h / 2))
    # caps: make sure they face down/up irrespective of interior heuristics
    return m.compute_normals(weld=True)


def blob(rx, ry, rz, nlat=8, nlon=12, amp=0.18, seed=0, hemisphere=False, flatten_base=None):
    """Lumpy UV-sphere (canopies, bushes, rubble mounds)."""
    rng = random.Random(seed)
    m = Mesh()
    disp = {}
    lat0 = 0.0 if hemisphere else -math.pi / 2
    grid = []
    for i in range(nlat + 1):
        phi = lat0 + (math.pi / 2 - lat0) * i / nlat
        row = []
        for j in range(nlon + 1):
            th = 2 * math.pi * j / nlon
            key = (i, j % nlon) if 0 < i < nlat else (i, 0)
            if key not in disp:
                disp[key] = 1.0 + rng.uniform(-amp, amp)
            k = disp[key]
            x = rx * math.cos(phi) * math.cos(th) * k
            y = ry * math.cos(phi) * math.sin(th) * k
            z = rz * math.sin(phi) * k
            if flatten_base is not None:
                z = max(z, flatten_base)
            row.append(m.vert((x, y, z), (j / nlon, i / nlat)))
        grid.append(row)
    for i in range(nlat):
        for j in range(nlon):
            m.quad(grid[i][j], grid[i][j + 1], grid[i + 1][j + 1], grid[i + 1][j])
    if hemisphere:
        c = m.vert((0, 0, 0), (0.5, 0.5))
        for j in range(nlon):
            m.tri(c, grid[0][j + 1], grid[0][j])
    m.F = [f for f in m.F if len({m.P[f[0]], m.P[f[1]], m.P[f[2]]}) == 3]
    m.orient_outward((0, 0, rz * 0.35 if hemisphere else 0.0))
    return m.compute_normals(weld=True)


def gable_roof(length, width, rise, overhang=0.35, thickness=0.12):
    """Pitched roof along X centred at origin, eaves at z=0. Returns (roof, gables)."""
    L = length / 2 + overhang
    W = width / 2 + overhang
    roof = Mesh()
    for side in (1, -1):
        for off in (0.0, -thickness):
            a = roof.vert((-L, side * W, off), (0, 0))
            b = roof.vert((L, side * W, off), (1, 0))
            c = roof.vert((L, 0, rise + off), (1, 1))
            d = roof.vert((-L, 0, rise + off), (0, 1))
            roof.quad(a, b, c, d)
            n_out = (0.0, side * rise, W) if off == 0.0 else (0.0, -side * rise, -W)
            sub = Mesh()
            sub.P, sub.F = roof.P, roof.F[-2:]
            sub.orient_dir(n_out)
            roof.F[-2:] = sub.F
    roof.compute_normals()
    gables = Mesh()
    hw = width / 2
    for sx in (1, -1):
        x = sx * length / 2
        a = gables.vert((x, -hw, 0), (0, 0))
        b = gables.vert((x, hw, 0), (1, 0))
        c = gables.vert((x, 0, rise * hw / W), (0.5, 0.45))
        gables.tri(a, b, c)
        sub = Mesh()
        sub.P, sub.F = gables.P, gables.F[-1:]
        sub.orient_dir((sx, 0, 0))
        gables.F[-1:] = sub.F
    gables.compute_normals()
    return roof, gables


def walls(length, width, height, uv_floors=1.0):
    """Four outward-facing walls (front = +Y face, back = -Y, sides = ±X).
    Returns dict name->Mesh so different facade textures can be applied."""
    out = {}
    hl, hw = length / 2, width / 2
    spec = {'front': ((-hl, hw), (hl, hw), (0, 1, 0)), 'back': ((hl, -hw), (-hl, -hw), (0, -1, 0)),
            'left': ((-hl, -hw), (-hl, hw), (-1, 0, 0)), 'right': ((hl, hw), (hl, -hw), (1, 0, 0))}
    for name, (p0, p1, n) in spec.items():
        m = Mesh()
        a = m.vert((p0[0], p0[1], 0), (0, 0))
        b = m.vert((p1[0], p1[1], 0), (1, 0))
        c = m.vert((p1[0], p1[1], height), (1, uv_floors))
        d = m.vert((p0[0], p0[1], height), (0, uv_floors))
        m.quad(a, b, c, d)
        m.orient_dir(n).compute_normals()
        out[name] = m
    return out


def jagged_wall(length, thickness, heights, seed=0):
    """A broken wall along X: the top edge follows ``heights`` (one per column edge)."""
    m = Mesh()
    n = len(heights) - 1
    hmax = max(heights)
    ht = thickness / 2
    for side in (1, -1):
        for k in range(n):
            x0 = -length / 2 + length * k / n
            x1 = -length / 2 + length * (k + 1) / n
            a = m.vert((x0, side * ht, 0), (k / n, 0))
            b = m.vert((x1, side * ht, 0), ((k + 1) / n, 0))
            c = m.vert((x1, side * ht, heights[k + 1]), ((k + 1) / n, heights[k + 1] / hmax))
            d = m.vert((x0, side * ht, heights[k]), (k / n, heights[k] / hmax))
            m.quad(a, b, c, d)
    for k in range(n):  # broken top surfaces
        x0 = -length / 2 + length * k / n
        x1 = -length / 2 + length * (k + 1) / n
        a = m.vert((x0, -ht, heights[k]), (0, 0))
        b = m.vert((x1, -ht, heights[k + 1]), (1, 0))
        c = m.vert((x1, ht, heights[k + 1]), (1, 0.05))
        d = m.vert((x0, ht, heights[k]), (0, 0.05))
        m.quad(a, b, c, d)
    for sx, hh in ((-1, heights[0]), (1, heights[-1])):
        x = sx * length / 2
        a = m.vert((x, -ht, 0), (0, 0))
        b = m.vert((x, ht, 0), (0.05, 0))
        c = m.vert((x, ht, hh), (0.05, hh / hmax))
        d = m.vert((x, -ht, hh), (0, hh / hmax))
        m.quad(a, b, c, d)
    m.orient_outward((0, 0, min(heights) * 0.5))
    return m.compute_normals()


def disc(points, z=0.0, uv_size=None):
    """Flat polygon (CCW points, star-shaped about its centroid), facing +Z."""
    m = Mesh()
    cx = sum(p[0] for p in points) / len(points)
    cy = sum(p[1] for p in points) / len(points)
    s = uv_size or max(max(abs(p[0] - cx), abs(p[1] - cy)) for p in points) * 2
    c = m.vert((cx, cy, z), (0.5, 0.5))
    ring = [m.vert((p[0], p[1], z), (0.5 + (p[0] - cx) / s, 0.5 + (p[1] - cy) / s)) for p in points]
    for j in range(len(ring)):
        m.tri(c, ring[j], ring[(j + 1) % len(ring)])
    return m.orient_dir((0, 0, 1)).compute_normals()


def tiled_quad(x0, y0, x1, y1, z=0.0):
    """One ground / road tile facing +Z with UV 0..1 (no texture wrapping needed)."""
    m = Mesh()
    a = m.vert((x0, y0, z), (0, 0))
    b = m.vert((x1, y0, z), (1, 0))
    c = m.vert((x1, y1, z), (1, 1))
    d = m.vert((x0, y1, z), (0, 1))
    m.quad(a, b, c, d)
    return m.orient_dir((0, 0, 1)).compute_normals()


def signed_volume(mesh):
    """Positive for a closed mesh whose triangles face outward."""
    v = 0.0
    for a, b, c in mesh.F:
        v += _dot(mesh.P[a], _cross(mesh.P[b], mesh.P[c])) / 6.0
    return v
