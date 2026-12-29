#!/usr/bin/env python3
"""Render a top-down map (PNG) of the generated world with the planned survey.

    python3 tools/render_layout.py [--alt 15] [--out docs/layout.png]

Uses the terrain function and layout tables of tools/generate_environment.py.
"""
import argparse
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, PKG)

import generate_environment as G  # noqa: E402
from disaster_relief_uav.coverage import lawnmower, path_length  # noqa: E402
from disaster_relief_uav.geometry import DownCamera  # noqa: E402
from procgen.image import Img, hexc  # noqa: E402

X0, X1, Y0, Y1, PPM = -45.0, 110.0, -60.0, 60.0, 6.0


def to_px(x, y):
    return (x - X0) * PPM, (Y1 - y) * PPM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--alt', type=float, default=15.0, help='scan altitude AGL [m]')
    ap.add_argument('--overlap', type=float, default=0.3)
    ap.add_argument('--out', default=os.path.join(PKG, 'docs', 'layout.png'))
    a = ap.parse_args()

    W, H = int((X1 - X0) * PPM), int((Y1 - Y0) * PPM)
    img = Img(W, H, hexc('9a9688'))
    for j in range(H):
        for i in range(W):
            d = G.land(X0 + i / PPM, Y1 - j / PPM)
            if d > -0.04:
                img.put(i, j, hexc('5d7d36') if d > 1.8 else hexc('5a4632'))
    for x0, y0, x1, y1 in G.PADDY:
        img.rect(*to_px(x0, y1), *to_px(x1, y0), hexc('7f9c46'))
    for pts, w, colour, skip in ((G.EMBANKMENT, 3.8, '45474a', G.BREACH), (G.LANE, 2.4, '9a4a36', (1e9, 1e9))):
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            n = int(math.hypot(x1 - x0, y1 - y0) * 3)
            for k in range(n + 1):
                x, y = x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n
                if X0 < x < X1 and not skip[0] < x < skip[1]:
                    img.circle(*to_px(x, y), w / 2 * PPM, hexc(colour), wrap=False)
    colours = {'pucca': 'd07a6a', 'two': 'd8b45a', 'brick': '8a3b2a', 'hut': 'a58a55', 'tin': 'a5a9aa', 'temple': 'e8742a',
               'school': 'd8b45a'}
    for name, x, y, z, _yaw in G.BUILDINGS:
        px, py = to_px(x, y)
        s = (2.4 if name.startswith('hut') else 3.2) * PPM
        img.rect(px - s - 2, py - s - 2, px + s + 2, py + s + 2, hexc('4a6a8a' if z < -0.3 else '2a2a2a'))
        img.rect(px - s, py - s, px + s, py + s, hexc(colours[name.split('_')[0]]))
    for name, x, y, _z, _yaw in G.PROPS:
        px, py = to_px(x, y)
        if name == 'helipad':
            img.rect(px - 3 * PPM, py - 3 * PPM, px + 3 * PPM, py + 3 * PPM, hexc('f0f0f0'))
        else:
            c = '1f5fa8' if 'blue' in name else 'e0701f' if 'orange' in name or name == 'rescue_boat' else 'c9c0ae'
            img.circle(px, py, 1.2 * PPM, hexc(c), wrap=False)
    for name, x, y in G.VEGETATION:
        r = 2.2 if name.startswith(('palm', 'mango')) else 1.0
        img.circle(*to_px(x, y), r * PPM, hexc('2f5a28'), a=0.9, wrap=False)

    cam = DownCamera(960, 720, 1.3)
    swath, along = cam.ground_size(a.alt)
    xa0, xa1, ya0, ya1 = G.SEARCH_AREA
    wps, spacing = lawnmower(xa0, xa1, ya0, ya1, swath, a.overlap, start_near=(0, 0))
    yellow, cyan = hexc('ffd23f'), hexc('3fd2ff')
    for (x0, y0), (x1, y1) in zip([(xa0, ya0), (xa1, ya0), (xa1, ya1), (xa0, ya1)],
                                  [(xa1, ya0), (xa1, ya1), (xa0, ya1), (xa0, ya0)]):
        img.line(*to_px(x0, y0), *to_px(x1, y1), 2, yellow, wrap=False)
    pts = [(0.0, 0.0)] + wps + [(0.0, 0.0)]
    for p, q in zip(pts, pts[1:]):
        img.line(*to_px(*p), *to_px(*q), 1, cyan, a=0.9, wrap=False)
    # camera swath of the first lane, to show coverage
    fx = wps[0][0]
    img.rect(to_px(fx - swath / 2, 0)[0], to_px(0, ya1)[1], to_px(fx + swath / 2, 0)[0], to_px(0, ya0)[1],
             hexc('3fd2ff'), a=0.18)

    for (sid, _m, x, y, _yaw) in G.SURVIVORS:
        px, py = to_px(x, y)
        img.ring(px, py, 9, 11, hexc('ff3b3b'))
        img.circle(px, py, 4, hexc('ff3b3b'), wrap=False)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    img.save(a.out)
    print('swath %.1f m x %.1f m, lane spacing %.1f m, %d lanes, survey path %.0f m -> %s'
          % (swath, along, spacing, len(wps) // 2, path_length(pts), a.out))


if __name__ == '__main__':
    main()
