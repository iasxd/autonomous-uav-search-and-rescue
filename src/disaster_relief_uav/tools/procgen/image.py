"""Minimal RGB image buffer, tileable noise fields and a PNG writer (stdlib only)."""
import math
import random
import struct
import zlib


def clamp01(v):
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)


def mix(c1, c2, t):
    return (c1[0] + (c2[0] - c1[0]) * t,
            c1[1] + (c2[1] - c1[1]) * t,
            c1[2] + (c2[2] - c1[2]) * t)


def hexc(h):
    h = h.lstrip('#')
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


# ---------------------------------------------------------------------------
# Tileable noise. All fields wrap seamlessly at the image borders, so textures
# can be repeated on adjacent ground / road tiles without visible seams.
# ---------------------------------------------------------------------------
def fbm_field(w, h, seed, period=4, octaves=4, persistence=0.5, period_y=None):
    """Tileable fractal value noise in [0, 1]. Returns a flat list (row-major)."""
    rng = random.Random(seed)
    out = [0.0] * (w * h)
    amp = 1.0
    total = 0.0
    py0 = period_y if period_y is not None else period
    for o in range(octaves):
        px = period * (2 ** o)
        py = py0 * (2 ** o)
        tab = [rng.random() for _ in range(px * py)]
        xs = []
        for x in range(w):
            f = x * px / w
            i = int(f)
            t = f - i
            t = t * t * (3.0 - 2.0 * t)
            xs.append((i % px, (i + 1) % px, t))
        for y in range(h):
            f = y * py / h
            j = int(f)
            ty = f - j
            ty = ty * ty * (3.0 - 2.0 * ty)
            r0 = tab[(j % py) * px:(j % py) * px + px]
            r1 = tab[((j + 1) % py) * px:((j + 1) % py) * px + px]
            base = y * w
            for x in range(w):
                i0, i1, tx = xs[x]
                a0 = r0[i0]
                a = a0 + (r0[i1] - a0) * tx
                b0 = r1[i0]
                b = b0 + (r1[i1] - b0) * tx
                out[base + x] += amp * (a + (b - a) * ty)
        total += amp
        amp *= persistence
    inv = 1.0 / total
    return [v * inv for v in out]


def stretch(field, lo=None, hi=None):
    """Normalise a field to the full [0, 1] range."""
    lo = min(field) if lo is None else lo
    hi = max(field) if hi is None else hi
    s = 1.0 / max(hi - lo, 1e-9)
    return [clamp01((v - lo) * s) for v in field]


def worley_field(w, h, seed, cells=8):
    """Tileable cellular noise. Returns (f1 distance list, cell id list)."""
    rng = random.Random(seed)
    pts = [[(rng.random(), rng.random()) for _ in range(cells)] for _ in range(cells)]
    f1 = [0.0] * (w * h)
    ids = [0] * (w * h)
    cw = 1.0 / cells
    for y in range(h):
        fy = (y + 0.5) / h * cells
        cy = int(fy)
        for x in range(w):
            fx = (x + 0.5) / w * cells
            cx = int(fx)
            best = 9.0
            bid = 0
            for dy in (-1, 0, 1):
                gy = cy + dy
                for dx in (-1, 0, 1):
                    gx = cx + dx
                    px, py = pts[gy % cells][gx % cells]
                    ddx = gx + px - fx
                    ddy = gy + py - fy
                    d = ddx * ddx + ddy * ddy
                    if d < best:
                        best = d
                        bid = (gy % cells) * cells + (gx % cells)
            f1[y * w + x] = math.sqrt(best)
            ids[y * w + x] = bid
    del cw
    return f1, ids


class Img:
    def __init__(self, w, h, color=(0.0, 0.0, 0.0)):
        self.w = w
        self.h = h
        n = w * h
        self.r = [color[0]] * n
        self.g = [color[1]] * n
        self.b = [color[2]] * n

    def put(self, x, y, c, a=1.0, wrap=True):
        if wrap:
            x %= self.w
            y %= self.h
        elif not (0 <= x < self.w and 0 <= y < self.h):
            return
        i = y * self.w + x
        if a >= 1.0:
            self.r[i], self.g[i], self.b[i] = c
        else:
            self.r[i] += (c[0] - self.r[i]) * a
            self.g[i] += (c[1] - self.g[i]) * a
            self.b[i] += (c[2] - self.b[i]) * a

    def get(self, x, y):
        i = (y % self.h) * self.w + (x % self.w)
        return (self.r[i], self.g[i], self.b[i])

    def shade(self, field, lo, hi):
        """Multiply brightness by lo..hi following a [0,1] field."""
        for i, f in enumerate(field):
            k = lo + (hi - lo) * f
            self.r[i] *= k
            self.g[i] *= k
            self.b[i] *= k

    def rect(self, x0, y0, x1, y1, c, a=1.0, wrap=False):
        for y in range(int(y0), int(math.ceil(y1))):
            for x in range(int(x0), int(math.ceil(x1))):
                self.put(x, y, c, a, wrap)

    def circle(self, cx, cy, rad, c, a=1.0, wrap=True, soft=1.0):
        for y in range(int(cy - rad - 1), int(cy + rad + 2)):
            for x in range(int(cx - rad - 1), int(cx + rad + 2)):
                d = math.hypot(x - cx, y - cy)
                if d <= rad:
                    k = clamp01((rad - d) / soft)
                    self.put(x, y, c, a * k, wrap)

    def ring(self, cx, cy, r0, r1, c, a=1.0):
        for y in range(int(cy - r1 - 1), int(cy + r1 + 2)):
            for x in range(int(cx - r1 - 1), int(cx + r1 + 2)):
                d = math.hypot(x - cx, y - cy)
                if r0 <= d <= r1:
                    self.put(x, y, c, a, wrap=False)

    def line(self, x0, y0, x1, y1, width, c, a=1.0, wrap=True):
        n = int(max(abs(x1 - x0), abs(y1 - y0)) + 1)
        hw = width / 2.0
        for k in range(n + 1):
            t = k / max(n, 1)
            x = x0 + (x1 - x0) * t
            y = y0 + (y1 - y0) * t
            for yy in range(int(y - hw), int(y + hw) + 1):
                for xx in range(int(x - hw), int(x + hw) + 1):
                    self.put(xx, yy, c, a, wrap)

    def crack(self, rng, x, y, length, width, c, a=0.8, angle=None, wrap=True):
        ang = rng.uniform(0, 2 * math.pi) if angle is None else angle
        for _ in range(int(length)):
            ang += rng.uniform(-0.45, 0.45)
            nx = x + math.cos(ang) * 2.0
            ny = y + math.sin(ang) * 2.0
            self.line(x, y, nx, ny, width, c, a, wrap)
            x, y = nx, ny
            if rng.random() < 0.04:
                self.crack(rng, x, y, length * 0.3, max(1, width - 1), c, a, None, wrap)

    def save(self, path):
        raw = bytearray()
        for y in range(self.h):
            raw.append(0)
            base = y * self.w
            for x in range(self.w):
                i = base + x
                raw.append(int(clamp01(self.r[i]) * 255 + 0.5))
                raw.append(int(clamp01(self.g[i]) * 255 + 0.5))
                raw.append(int(clamp01(self.b[i]) * 255 + 0.5))

        def chunk(tag, data):
            body = tag + data
            return struct.pack('>I', len(data)) + body + struct.pack('>I', zlib.crc32(body) & 0xFFFFFFFF)

        png = b'\x89PNG\r\n\x1a\n'
        png += chunk(b'IHDR', struct.pack('>IIBBBBB', self.w, self.h, 8, 2, 0, 0, 0))
        png += chunk(b'IDAT', zlib.compress(bytes(raw), 9))
        png += chunk(b'IEND', b'')
        with open(path, 'wb') as f:
            f.write(png)
