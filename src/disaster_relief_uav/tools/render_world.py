#!/usr/bin/env python3
"""Photograph the world with Gazebo's renderer (headless) -> docs/world_*.png.

    source /opt/ros/jazzy/setup.bash && python3 tools/render_world.py [--out DIR]
"""
import argparse
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PKG, 'launch'))
from disaster_relief_launch_common import gpu_env  # noqa: E402

VIEWS = {  # name: (eye, target, horizontal fov)
    'overview': ((-30, -62, 48), (40, 0, 0), 1.1),
    'village': ((14, -8, 9), (40, 14, 0), 1.2),
    'embankment': ((30, -34, 10), (56, -8, 0), 1.2),
    'uav_camera': ((29, 12, 15), None, 1.3),            # straight down: what the detector sees
    'uav_camera_2': ((62, -18, 15), None, 1.3),
    'camp': ((14, -10, 6), (-12, 6, 0), 1.2),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=os.path.join(PKG, 'docs'))
    a = ap.parse_args()
    os.environ['GZ_PARTITION'] = 'render_world_%d' % os.getpid()   # never mixes with a running simulation
    os.environ.setdefault('GZ_IP', '127.0.0.1')
    from gz.msgs10.image_pb2 import Image
    from gz.transport13 import Node
    from PIL import Image as Pil

    sdf = open(os.path.join(PKG, 'worlds', 'disaster_zone.sdf')).read()
    for b in re.findall(r'\s*<include>.*?</include>', sdf, flags=re.S):
        if 'x500_relief' in b or 'medkit' in b:
            sdf = sdf.replace(b, '', 1)
    cams = ''
    for name, (eye, target, fov) in VIEWS.items():
        if target is None:
            pitch, yaw = math.pi / 2, math.pi / 2
        else:
            d = [t - e for e, t in zip(eye, target)]
            pitch, yaw = math.atan2(-d[2], math.hypot(d[0], d[1])), math.atan2(d[1], d[0])
        cams += ('<model name="cam_%s"><static>true</static><pose>%g %g %g 0 %g %g</pose><link name="l"><sensor name="c" '
                 'type="camera"><topic>/render/%s</topic><always_on>1</always_on><update_rate>2</update_rate><camera>'
                 '<horizontal_fov>%g</horizontal_fov><image><width>1280</width><height>720</height></image><clip><near>0.1'
                 '</near><far>900</far></clip></camera></sensor></link></model>\n' % (name, *eye, pitch, yaw, name, fov))
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'w.sdf')
        open(path, 'w').write(sdf.replace('</world>', cams + '</world>'))
        env = dict(os.environ, **gpu_env())
        env['GZ_SIM_RESOURCE_PATH'] = os.path.join(PKG, 'models')
        gz = subprocess.Popen(['gz', 'sim', '-s', '-r', '--headless-rendering', '-v', '1', path], env=env,
                              start_new_session=True)
        try:
            node, got = Node(), {}
            for name in VIEWS:
                node.subscribe(Image, '/render/' + name, lambda m, n=name: got.setdefault(n, []).append(m))
            t0 = time.time()
            while time.time() - t0 < 60 and not all(len(got.get(n, ())) >= 3 for n in VIEWS):
                time.sleep(0.2)
            os.makedirs(a.out, exist_ok=True)
            for name, msgs in got.items():
                m = msgs[-1]
                Pil.frombytes('RGB', (m.width, m.height), m.data).save(os.path.join(a.out, 'world_%s.png' % name), optimize=True)
            print('%d/%d views -> %s' % (len(got), len(VIEWS), a.out))
        finally:
            os.killpg(gz.pid, signal.SIGKILL)


if __name__ == '__main__':
    main()
