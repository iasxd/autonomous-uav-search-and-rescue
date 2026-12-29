"""Procedural texture recipes. Every function returns an ``Img``.

Conventions: texture row 0 is the *top* of the image; meshes use the OBJ
convention (v = 0 at the image bottom), so "up" on a wall is up in the image.
"""
import math
import random

from .image import Img, clamp01, fbm_field, hexc, mix, stretch, worley_field


def _palette_fill(img, field, stops):
    """Colour each pixel by a piecewise-linear palette over a [0,1] field."""
    for i, f in enumerate(field):
        for k in range(len(stops) - 1):
            t0, c0 = stops[k]
            t1, c1 = stops[k + 1]
            if f <= t1 or k == len(stops) - 2:
                t = clamp01((f - t0) / max(t1 - t0, 1e-6))
                img.r[i], img.g[i], img.b[i] = mix(c0, c1, t)
                break


# --------------------------------------------------------------------- ground
def ground_grass(size=512, seed=1):
    img = Img(size, size)
    big = stretch(fbm_field(size, size, seed, period=3, octaves=5))
    _palette_fill(img, big, [(0.0, hexc('4b5d2a')), (0.45, hexc('5f7434')),
                             (0.7, hexc('76803f')), (1.0, hexc('8c8a4e'))])
    fine = fbm_field(size, size, seed + 7, period=64, octaves=2)
    img.shade(fine, 0.72, 1.18)
    rng = random.Random(seed)
    # bare soil patches and dry tufts
    for _ in range(14):
        img.circle(rng.uniform(0, size), rng.uniform(0, size), rng.uniform(4, 14),
                   hexc('6b5a3e'), a=0.45, soft=6)
    for _ in range(900):
        x, y = rng.randrange(size), rng.randrange(size)
        img.line(x, y, x + rng.uniform(-2, 2), y - rng.uniform(2, 5), 1,
                 hexc('a3a066') if rng.random() < 0.5 else hexc('3c4d22'), a=0.55)
    return img


def ground_dirt(size=512, seed=2):
    img = Img(size, size)
    f = stretch(fbm_field(size, size, seed, period=4, octaves=5))
    _palette_fill(img, f, [(0.0, hexc('5a4630')), (0.5, hexc('7a6044')), (1.0, hexc('9b8262'))])
    img.shade(fbm_field(size, size, seed + 3, period=48, octaves=2), 0.8, 1.15)
    rng = random.Random(seed)
    for _ in range(700):  # pebbles
        c = mix(hexc('8f8a80'), hexc('5b5650'), rng.random())
        img.circle(rng.uniform(0, size), rng.uniform(0, size), rng.uniform(0.8, 2.6), c, a=0.9)
    for _ in range(6):
        img.crack(rng, rng.uniform(0, size), rng.uniform(0, size), 40, 1, hexc('3b2e20'), a=0.5)
    return img


def ground_mud(size=512, seed=3):
    img = Img(size, size)
    f = stretch(fbm_field(size, size, seed, period=3, octaves=5))
    _palette_fill(img, f, [(0.0, hexc('3a2f22')), (0.55, hexc('4f3f2c')), (1.0, hexc('6a5a44'))])
    wet = fbm_field(size, size, seed + 11, period=5, octaves=3)
    for i, v in enumerate(wet):  # darker glossy wet patches
        if v > 0.58:
            k = clamp01((v - 0.58) * 6)
            img.r[i] = img.r[i] * (1 - 0.35 * k) + 0.18 * 0.35 * k
            img.g[i] = img.g[i] * (1 - 0.35 * k) + 0.16 * 0.35 * k
            img.b[i] = img.b[i] * (1 - 0.35 * k) + 0.13 * 0.35 * k
    rng = random.Random(seed)
    for _ in range(12):  # tyre / foot tracks
        x, y = rng.uniform(0, size), rng.uniform(0, size)
        img.line(x, y, x + rng.uniform(-60, 60), y + rng.uniform(-60, 60), 3, hexc('2d241a'), a=0.35)
    return img


def water_muddy(size=256, seed=4):
    img = Img(size, size)
    f = stretch(fbm_field(size, size, seed, period=4, octaves=4))
    _palette_fill(img, f, [(0.0, hexc('4a4232')), (0.6, hexc('6b604a')), (1.0, hexc('8d8570'))])
    rip = fbm_field(size, size, seed + 5, period=16, octaves=2, period_y=4)
    img.shade(rip, 0.85, 1.2)
    return img


# ---------------------------------------------------------------------- roads
def asphalt(size=512, seed=5, markings=True, damage=True):
    """u (x) runs along the road (one 10 m segment), v (y) across the width."""
    img = Img(size, size)
    f = stretch(fbm_field(size, size, seed, period=8, octaves=4))
    _palette_fill(img, f, [(0.0, hexc('2e2f31')), (0.5, hexc('3d3e40')), (1.0, hexc('505154'))])
    rng = random.Random(seed)
    for _ in range(2500):  # aggregate speckle
        img.put(rng.randrange(size), rng.randrange(size), hexc('6a6a6a'), a=0.5)
    if markings:
        white, yellow = hexc('d8d8d0'), hexc('d9b43a')
        for yy in (int(size * 0.07), int(size * 0.93)):
            img.rect(0, yy - 4, size, yy + 4, white, a=0.85)
        dash = size // 2
        img.rect(size * 0.1, size / 2 - 4, size * 0.1 + dash * 0.6, size / 2 + 4, yellow, a=0.85)
        img.rect(size * 0.6, size / 2 - 4, size * 0.6 + dash * 0.6, size / 2 + 4, yellow, a=0.85)
    if damage:
        for _ in range(5):
            img.crack(rng, rng.uniform(0, size), rng.uniform(size * 0.15, size * 0.85), 60, 2,
                      hexc('141414'), a=0.85, wrap=False)
        for _ in range(3):  # potholes
            cx, cy = rng.uniform(40, size - 40), rng.uniform(60, size - 60)
            img.circle(cx, cy, rng.uniform(8, 18), hexc('1d1a17'), a=0.9, soft=4, wrap=False)
    return img


# ---------------------------------------------------------------- vegetation
def bark(size=256, seed=6, burnt=False):
    img = Img(size, size)
    f = stretch(fbm_field(size, size, seed, period=12, octaves=4, period_y=2))
    if burnt:
        stops = [(0.0, hexc('0e0d0c')), (0.6, hexc('26221f')), (1.0, hexc('4a4540'))]
    else:
        stops = [(0.0, hexc('2f2318')), (0.5, hexc('4e3b29')), (1.0, hexc('6e5a45'))]
    _palette_fill(img, f, stops)
    groove = fbm_field(size, size, seed + 1, period=24, octaves=2, period_y=3)
    for i, v in enumerate(groove):
        if v < 0.38:
            k = 0.55
            img.r[i] *= k
            img.g[i] *= k
            img.b[i] *= k
    if burnt:
        rng = random.Random(seed)
        for _ in range(60):
            img.circle(rng.uniform(0, size), rng.uniform(0, size), rng.uniform(1, 3), hexc('6b6660'), a=0.4)
    return img


def leaves(size=512, seed=7, base=('2f4d1d', '4b6e2a', '6f8f3a'), cells=26):
    img = Img(size, size)
    f1, ids = worley_field(size, size, seed, cells=cells)
    rng = random.Random(seed)
    tints = [rng.random() for _ in range(cells * cells)]
    c0, c1, c2 = (hexc(c) for c in base)
    for i in range(size * size):
        t = tints[ids[i]]
        col = mix(c0, c1, t) if t < 0.6 else mix(c1, c2, (t - 0.6) / 0.4)
        k = clamp01(1.25 - f1[i] * 1.6)  # dark gaps between leaf clumps
        img.r[i], img.g[i], img.b[i] = col[0] * k, col[1] * k, col[2] * k
    img.shade(fbm_field(size, size, seed + 2, period=4, octaves=3), 0.75, 1.15)
    return img


def pine_needles(size=256, seed=8):
    img = Img(size, size)
    f = stretch(fbm_field(size, size, seed, period=4, octaves=3))
    _palette_fill(img, f, [(0.0, hexc('172917')), (0.6, hexc('24402a')), (1.0, hexc('3a5a34'))])
    rng = random.Random(seed)
    for _ in range(2200):
        x, y = rng.uniform(0, size), rng.uniform(0, size)
        a = rng.uniform(-0.6, 0.6) + math.pi / 2
        img.line(x, y, x + math.cos(a) * 6, y + math.sin(a) * 6, 1,
                 hexc('4f7a45') if rng.random() < 0.4 else hexc('0f1d10'), a=0.6)
    return img


def dry_grass(size=256, seed=9):
    img = Img(size, size)
    f = stretch(fbm_field(size, size, seed, period=24, octaves=2, period_y=3))
    _palette_fill(img, f, [(0.0, hexc('5b6a2b')), (0.5, hexc('8a8a43')), (1.0, hexc('b3a865'))])
    return img


# ------------------------------------------------------------------ buildings
def _plaster(img, seed, color):
    f = fbm_field(img.w, img.h, seed, period=6, octaves=4)
    base = hexc(color)
    for i, v in enumerate(f):
        k = 0.82 + 0.3 * v
        img.r[i], img.g[i], img.b[i] = base[0] * k, base[1] * k, base[2] * k


def _window(img, x0, y0, x1, y1, broken=False, rng=None):
    frame = hexc('e6e1d6')
    img.rect(x0 - 3, y0 - 3, x1 + 3, y1 + 3, frame)
    glass_top, glass_bot = hexc('6f8796'), hexc('2b3740')
    for y in range(int(y0), int(y1)):
        c = mix(glass_top, glass_bot, (y - y0) / max(y1 - y0, 1))
        img.rect(x0, y, x1, y + 1, c)
    img.rect((x0 + x1) / 2 - 1, y0, (x0 + x1) / 2 + 1, y1, frame)
    if broken and rng is not None:
        img.rect(x0, y0, x1, y1, hexc('0c0c0e'), a=0.75)
        for _ in range(3):
            img.line(rng.uniform(x0, x1), y0, rng.uniform(x0, x1), y1, 1, hexc('9fb0bb'), a=0.6, wrap=False)


def facade(width, height, floors, front, seed, color='d6c7a8', damaged=False):
    """A wall texture of ``floors`` storeys; ``front`` adds a door."""
    img = Img(width, height)
    _plaster(img, seed, color)
    rng = random.Random(seed)
    fh = height / floors
    cols = 3 if width >= height * 0.9 / floors * 2 else 2
    for fl in range(floors):
        top = height - (fl + 1) * fh  # image rows grow downward
        for c in range(cols):
            cx = width * (c + 0.5) / cols
            if front and fl == 0 and c == cols // 2:
                img.rect(cx - fh * 0.16, top + fh * 0.28, cx + fh * 0.16, top + fh, hexc('5a3b24'))
                img.rect(cx - fh * 0.16, top + fh * 0.28, cx + fh * 0.16, top + fh * 0.3, hexc('2b1d12'))
                continue
            w2, h2 = fh * 0.17, fh * 0.2
            _window(img, cx - w2, top + fh * 0.32, cx + w2, top + fh * 0.32 + 2 * h2,
                    broken=damaged and rng.random() < 0.6, rng=rng)
    img.rect(0, height - 10, width, height, hexc('7c7468'))  # plinth
    if damaged:
        for _ in range(7):
            img.crack(rng, rng.uniform(0, width), rng.uniform(0, height), 50, 2, hexc('3d362e'), a=0.8, wrap=False)
        soot = fbm_field(width, height, seed + 9, period=3, octaves=3)
        for i, v in enumerate(soot):
            if v > 0.55:
                k = 1 - clamp01((v - 0.55) * 3) * 0.6
                img.r[i] *= k
                img.g[i] *= k
                img.b[i] *= k
    return img


def roof_tiles(size=512, seed=10, damaged=False):
    img = Img(size, size)
    rows = 16
    rng = random.Random(seed)
    for y in range(size):
        r = y * rows // size
        fy = (y * rows / size) - r
        for x in range(size):
            off = 0.5 if r % 2 else 0.0
            fx = (x * 10 / size + off) % 1.0
            base = mix(hexc('8a3b25'), hexc('a9553a'), ((r * 31 + int(x * 10 / size + off) * 17) % 7) / 7)
            k = 0.65 + 0.35 * fy  # each tile row darker at its top edge
            if fx < 0.04:
                k *= 0.6
            img.put(x, y, (base[0] * k, base[1] * k, base[2] * k))
    img.shade(fbm_field(size, size, seed + 1, period=6, octaves=3), 0.8, 1.1)
    if damaged:
        for _ in range(6):
            img.circle(rng.uniform(0, size), rng.uniform(0, size), rng.uniform(15, 45),
                       hexc('17120f'), a=0.95, soft=6)
    return img


def concrete(size=256, seed=11, stained=True):
    img = Img(size, size)
    f = stretch(fbm_field(size, size, seed, period=5, octaves=5))
    _palette_fill(img, f, [(0.0, hexc('77746e')), (0.6, hexc('97948d')), (1.0, hexc('b2afa8'))])
    rng = random.Random(seed)
    if stained:
        for _ in range(5):
            img.crack(rng, rng.uniform(0, size), rng.uniform(0, size), 35, 1, hexc('3d3b38'), a=0.7)
        for _ in range(4):  # exposed rebar
            y = rng.uniform(0, size)
            img.line(rng.uniform(0, size / 2), y, rng.uniform(size / 2, size), y + rng.uniform(-6, 6), 2,
                     hexc('6b3d22'), a=0.9)
    return img


def brick(size=256, seed=12):
    img = Img(size, size)
    rows = 12
    rng = random.Random(seed)
    mortar = hexc('b9b1a2')
    for y in range(size):
        r = y * rows // size
        fy = (y * rows / size) - r
        for x in range(size):
            off = 0.5 if r % 2 else 0.0
            fxr = x * 6 / size + off
            fx = fxr % 1.0
            if fy < 0.1 or fx < 0.05:
                img.put(x, y, mortar)
            else:
                t = ((r * 13 + int(fxr) * 7) % 9) / 9
                img.put(x, y, mix(hexc('7d3322'), hexc('a2513a'), t))
    img.shade(fbm_field(size, size, seed + 2, period=8, octaves=3), 0.75, 1.1)
    for _ in range(5):
        img.crack(rng, rng.uniform(0, size), rng.uniform(0, size), 30, 2, hexc('2a201c'), a=0.8)
    return img


def rubble(size=512, seed=13):
    img = Img(size, size)
    f1, ids = worley_field(size, size, seed, cells=14)
    rng = random.Random(seed)
    pal = [hexc(c) for c in ('8e8a83', 'a39f97', '7a3a28', 'a0573e', 'c2b79e', '5f5b56', '6b4a2e')]
    cols = [pal[rng.randrange(len(pal))] for _ in range(14 * 14)]
    for i in range(size * size):
        c = cols[ids[i]]
        k = 0.5 + 0.6 * clamp01(1.0 - f1[i] * 1.3)
        img.r[i], img.g[i], img.b[i] = c[0] * k, c[1] * k, c[2] * k
    img.shade(fbm_field(size, size, seed + 4, period=32, octaves=2), 0.8, 1.15)
    return img


def metal_sheet(size=256, seed=14, color='6f7f8c'):
    img = Img(size, size)
    base = hexc(color)
    for y in range(size):
        for x in range(size):
            k = 0.8 + 0.2 * math.cos(x / size * 2 * math.pi * 16)
            img.put(x, y, (base[0] * k, base[1] * k, base[2] * k))
    rust = fbm_field(size, size, seed, period=6, octaves=4, period_y=2)
    for i, v in enumerate(rust):
        if v > 0.56:
            t = clamp01((v - 0.56) * 5)
            c = mix((img.r[i], img.g[i], img.b[i]), hexc('7a4024'), t * 0.8)
            img.r[i], img.g[i], img.b[i] = c
    return img


# --------------------------------------------------------- vehicles & props
def car_body(size=256, seed=15, color='9b1f1f'):
    img = Img(size, size)
    base = hexc(color)
    f = fbm_field(size, size, seed, period=6, octaves=3)
    for i, v in enumerate(f):
        k = 0.85 + 0.25 * v
        img.r[i], img.g[i], img.b[i] = base[0] * k, base[1] * k, base[2] * k
    rng = random.Random(seed)
    img.rect(0, size * 0.45, size, size * 0.5, hexc('202020'))  # trim line
    for _ in range(10):  # scratches & mud
        x, y = rng.uniform(0, size), rng.uniform(0, size)
        img.line(x, y, x + rng.uniform(-40, 40), y + rng.uniform(-8, 8), 1, hexc('c9c3b8'), a=0.6)
    mud = fbm_field(size, size, seed + 3, period=4, octaves=3)
    for y in range(size // 2, size):
        for x in range(size):
            i = y * size + x
            if mud[i] > 0.5:
                c = mix((img.r[i], img.g[i], img.b[i]), hexc('5a4630'), 0.7)
                img.r[i], img.g[i], img.b[i] = c
    return img


def car_glass(size=128, seed=16):
    img = Img(size, size, hexc('1c252c'))
    img.rect(0, 0, size, size * 0.12, hexc('2a2a2a'))
    img.rect(size * 0.47, 0, size * 0.53, size, hexc('2a2a2a'))
    rng = random.Random(seed)
    for _ in range(4):
        img.crack(rng, rng.uniform(0, size), rng.uniform(0, size), 20, 1, hexc('9aa8b0'), a=0.6, wrap=False)
    return img


def wood_planks(size=256, seed=17):
    img = Img(size, size)
    grain = fbm_field(size, size, seed, period=2, octaves=4, period_y=24)
    for y in range(size):
        plank = y * 5 // size
        tint = mix(hexc('6e4f32'), hexc('9c7650'), ((plank * 37) % 5) / 5)
        for x in range(size):
            k = 0.75 + 0.4 * grain[y * size + x]
            if (y * 5 / size) % 1.0 < 0.04:
                k = 0.35
            img.put(x, y, (tint[0] * k, tint[1] * k, tint[2] * k))
    return img


def tarp(size=256, seed=18, color='1f5fa8', stripe='e8e8e8'):
    img = Img(size, size, hexc(color))
    for y in range(size):
        if (y // 32) % 4 == 0:
            img.rect(0, y, size, y + 1, hexc(stripe))
    img.shade(fbm_field(size, size, seed, period=3, octaves=3), 0.8, 1.1)
    return img


def helipad(size=512):
    img = Img(size, size)
    _plaster(img, 19, '4a4b4d')
    c = size / 2
    img.ring(c, c, size * 0.40, size * 0.45, hexc('f2f2f2'))
    w = size * 0.07
    img.rect(c - size * 0.2, c - size * 0.24, c - size * 0.2 + w, c + size * 0.24, hexc('f2f2f2'))
    img.rect(c + size * 0.2 - w, c - size * 0.24, c + size * 0.2, c + size * 0.24, hexc('f2f2f2'))
    img.rect(c - size * 0.2, c - w / 2, c + size * 0.2, c + w / 2, hexc('f2f2f2'))
    img.rect(0, 0, size, 10, hexc('e0b02a'))
    img.rect(0, size - 10, size, size, hexc('e0b02a'))
    img.rect(0, 0, 10, size, hexc('e0b02a'))
    img.rect(size - 10, 0, size, size, hexc('e0b02a'))
    return img


def medkit(size=256):
    img = Img(size, size, hexc('f4f4f0'))
    img.rect(0, 0, size, size * 0.06, hexc('d32f2f'))
    img.rect(0, size * 0.94, size, size, hexc('d32f2f'))
    c = size / 2
    a, b = size * 0.11, size * 0.32
    img.rect(c - a, c - b, c + a, c + b, hexc('d32f2f'))
    img.rect(c - b, c - a, c + b, c + a, hexc('d32f2f'))
    return img


# ------------------------------------------------------ flooded Indian village
def flood_water(size=512, seed=31):
    """Silt-laden flood water under a grey monsoon sky: brown, with pale ripples reflecting the clouds."""
    img = Img(size, size)
    f = stretch(fbm_field(size, size, seed, period=3, octaves=5))
    _palette_fill(img, f, [(0.0, hexc('7f7767')), (0.45, hexc('8f8a7c')), (1.0, hexc('a3a59d'))])
    ripple = stretch(fbm_field(size, size, seed + 5, period=7, octaves=3, period_y=26))
    for i, v in enumerate(ripple):            # crests mirror the sky, troughs show the silt
        k = clamp01((v - 0.5) * 2.0) * 0.3
        img.r[i], img.g[i], img.b[i] = mix((img.r[i], img.g[i], img.b[i]), hexc('d5d8d2'), k)
    foam = fbm_field(size, size, seed + 6, period=4, octaves=4, period_y=16)
    for i, v in enumerate(foam):
        if v > 0.66:
            k = clamp01((v - 0.66) * 5) * 0.15
            img.r[i], img.g[i], img.b[i] = mix((img.r[i], img.g[i], img.b[i]), hexc('cdbf9e'), k)
    return img


def monsoon_grass(size=512, seed=32):
    img = Img(size, size)
    f = stretch(fbm_field(size, size, seed, period=4, octaves=5))
    _palette_fill(img, f, [(0.0, hexc('3b5523')), (0.5, hexc('4f6f2c')), (0.8, hexc('668338')), (1.0, hexc('7d7a45'))])
    img.shade(fbm_field(size, size, seed + 7, period=64, octaves=2), 0.72, 1.2)
    rng = random.Random(seed)
    for _ in range(18):
        img.circle(rng.uniform(0, size), rng.uniform(0, size), rng.uniform(5, 18), hexc('6b5637'), a=0.5, soft=8)
    return img


def paddy(size=256, seed=33):
    """Rows of rice shoots standing in brown water."""
    img = tinted('6c6850', seed, size)
    rng = random.Random(seed)
    n = 26
    for r in range(n):
        for c in range(n):
            x = (c + 0.5 + rng.uniform(-.2, .2)) * size / n
            y = (r + 0.5 + rng.uniform(-.2, .2)) * size / n
            img.circle(x, y, rng.uniform(3.2, 5.6), mix(hexc('3f7a25'), hexc('86ad3c'), rng.random()), a=0.9)
    return img


def thatch(size=256, seed=34, base=('5d4a2c', '8a7145', 'ab9560')):
    img = Img(size, size)
    f = stretch(fbm_field(size, size, seed, period=40, octaves=3, period_y=4))
    _palette_fill(img, f, [(0.0, hexc(base[0])), (0.5, hexc(base[1])), (1.0, hexc(base[2]))])
    for k in range(5):                       # overlapping layers
        img.rect(0, k * size / 5, size, k * size / 5 + 4, hexc('3a2d1a'), a=0.45)
    return img


def leaf(size=128, seed=35, c0='2d5a1e', c1='6f9a3a', rib='b5bd6a'):
    """Palm frond / banana leaf: u across the leaf, v along it."""
    img = Img(size, size)
    f = fbm_field(size, size, seed, period=4, octaves=2)
    for y in range(size):
        for x in range(size):
            slant = (y + abs(x - size / 2) * 0.9) * 22 / size
            img.put(x, y, mix(hexc(c0), hexc(c1), clamp01(0.45 * (slant % 1.0) + 0.6 * f[y * size + x])))
    img.rect(size * 0.47, 0, size * 0.53, size, hexc(rib))
    return img


def village_wall(color, door, seed, size=(256, 128)):
    """Painted plaster with grilled windows and the brown tide mark the flood leaves behind."""
    img = facade(size[0], size[1], 1, door, seed, color)
    n = fbm_field(size[0], size[1], seed + 3, period=8, octaves=3)
    for y in range(size[1]):
        for x in range(size[0]):
            i = y * size[0] + x
            t = clamp01((y / size[1] - 0.52 - 0.12 * (n[i] - 0.5)) * 9) * 0.6
            img.r[i], img.g[i], img.b[i] = mix((img.r[i], img.g[i], img.b[i]), hexc('6e5737'), t)
    return img


def tinted(color, seed, size=128, lo=0.8, hi=1.12, period=6):
    img = Img(size, size, hexc(color))
    img.shade(fbm_field(size, size, seed, period=period, octaves=4), lo, hi)
    return img


def temple(size=256, seed=36):
    img = Img(size, size, hexc('ece3d0'))
    for k in range(8):
        y = k * size / 8
        img.rect(0, y, size, y + size * 0.03, hexc('d9692a'))
        img.rect(0, y + size * 0.03, size, y + size * 0.045, hexc('a8321f'))
    img.shade(fbm_field(size, size, seed, period=5, octaves=3), 0.82, 1.08)
    return img


def bus(size=256, seed=37):
    img = Img(size, size, hexc('b8322a'))
    img.rect(0, size * 0.12, size, size * 0.5, hexc('e6dcc0'))
    for k in range(7):
        img.rect(size * (k + 0.12) / 7, size * 0.17, size * (k + 0.88) / 7, size * 0.43, hexc('26333b'))
    img.shade(fbm_field(size, size, seed, period=5, octaves=3), 0.75, 1.1)
    return img


def ALL_TEXTURES():
    """name -> zero-arg factory. Shared by every generated model."""
    return {
        'flood_water': flood_water,
        'monsoon_grass': monsoon_grass,
        'ground_mud': lambda: ground_mud(),
        'paddy': paddy,
        'hyacinth': lambda: leaves(size=256, seed=38, base=('2f6a24', '4f8f33', '86b552'), cells=20),
        'road': lambda: asphalt(size=256, seed=55, markings=False, damage=True),
        'brick': lambda: brick(),
        'concrete': lambda: concrete(),
        'bark': lambda: bark(size=128),
        'leaves': lambda: leaves(size=256, seed=39, base=('213f17', '35591f', '55762c'), cells=16),
        'palm_leaf': leaf,
        'banana_leaf': lambda: leaf(seed=40, c0='3f7a26', c1='8fba4a', rib='d0d890'),
        'thatch': thatch,
        'straw': lambda: thatch(size=128, seed=41, base=('8a7136', 'b89a50', 'd8bf78')),
        'mud_wall': lambda: tinted('9a7650', 42),
        'wall_blue_door': lambda: village_wall('5fa8a8', True, 43),
        'wall_blue': lambda: village_wall('5fa8a8', False, 44),
        'wall_pink_door': lambda: village_wall('cf8f86', True, 45),
        'wall_pink': lambda: village_wall('cf8f86', False, 46),
        'wall_yellow_door': lambda: village_wall('d8b45a', True, 47),
        'wall_yellow': lambda: village_wall('d8b45a', False, 48),
        'tin_sheet': lambda: metal_sheet(size=128, color='8b8f90'),
        'rubble': lambda: rubble(size=256),
        'wood_planks': lambda: wood_planks(size=128),
        'temple': temple,
        'bus': bus,
        'jute': lambda: tinted('b3a074', 49, lo=0.7, period=12),
        'tarp_blue': lambda: tarp(size=128),
        'tarp_orange': lambda: tarp(size=128, seed=28, color='d9661f', stripe='f0d0a0'),
        'helipad': lambda: helipad(),
        'medkit': lambda: medkit(),
    }
