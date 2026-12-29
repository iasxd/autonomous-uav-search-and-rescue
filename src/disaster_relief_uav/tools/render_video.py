#!/usr/bin/env python3
"""Turn a mission log (tools/record_mission.py) into a 1080p H.264 video for a second screen.

    source /opt/ros/jazzy/setup.bash
    python3 tools/render_video.py mission.pkl relief_uav.mp4          # whole video
    python3 tools/render_video.py mission.pkl out_dir --stills 20     # 20 evenly spaced frames as PNG

The recorded flight is replayed in Gazebo one video frame at a time (off-screen), so the result is smooth
whatever the speed of this PC. Needs ffmpeg with libx264: from apt, or `pip install imageio-ffmpeg`.
"""
import argparse
import bisect
import math
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

import pickle

import cv2
import numpy as np
from PIL import Image as Pil
from PIL import ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PKG, 'launch'))
from disaster_relief_launch_common import gpu_env  # noqa: E402

W, H, FPS, HFOV = 1920, 1080, 30, 1.15
UAV = 'x500_relief_0'
KITS = ('medkit_1', 'medkit_2', 'medkit_3')
ROTORS = ((0.174, -0.174, 1), (-0.174, 0.174, 1), (0.174, 0.174, -1), (-0.174, -0.174, -1))
ROTOR_Z = 0.24 + 0.06
WORLD = 'replay'
TITLE_S, END_S, FADE_S = 7.0, 11.0, 0.6

# state: (heading, explanation, playback speed)
STATES = {
    'TAKEOFF': ('Taking off', 'The autopilot flies the whole mission. Nobody is steering.', 1.0),
    'SURVEY': ('Searching for survivors', 'Flying search lanes 15 m above the flooded village', 2.0),
    'VERIFY': ('Person detected', 'Hovering overhead to confirm and pin down the position', 1.0),
    'DESCEND': ('Delivering a medical kit', 'Descending to 8 m, just beside the survivor', 1.5),
    'HOLD_DROP': ('Delivering a medical kit', 'Holding still before the release', 1.0),
    'RELEASE': ('Medical kit released', 'A servo opens the payload bay', 1.0),
    'POST_DROP': ('Medical kit released', 'Tracking the kit to the ground', 1.0),
    'CLIMB': ('Back to the search', 'Climbing to search height', 2.0),
    'RESUME': ('Back to the search', 'Rejoining the search lane where it left off', 2.0),
    'RETURN': ('Returning to base', 'Search complete, flying back to the relief camp', 2.0),
    'LAND': ('Landing', 'Touching down on the helipad', 1.5),
}
DROP = ('DESCEND', 'HOLD_DROP', 'RELEASE', 'POST_DROP')
DELIVERED, REJECTED, NO_PAYLOAD = 4, 5, 6

INK, MUTED, PANEL = (255, 255, 255), (190, 200, 208), (14, 22, 30)
ORANGE, GREEN, CYAN = (255, 150, 40), (70, 210, 120), (90, 200, 240)


# ---------------------------------------------------------------------------------------------- small maths
def qmul(a, b):
    w, x, y, z = a
    W2, X, Y, Z = b
    return (w * W2 - x * X - y * Y - z * Z, w * X + x * W2 + y * Z - z * Y,
            w * Y - x * Z + y * W2 + z * X, w * Z + x * Y - y * X + z * W2)


def qrot(q, v):
    r = qmul(qmul(q, (0, *v)), (q[0], -q[1], -q[2], -q[3]))
    return np.array(r[1:])


def look_at(eye, target):
    d = np.subtract(target, eye)
    yaw, pitch = math.atan2(d[1], d[0]), math.atan2(-d[2], math.hypot(d[0], d[1]))
    return qmul((math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)), (math.cos(pitch / 2), 0, math.sin(pitch / 2), 0))


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


# ---------------------------------------------------------------------------------------------- mission log
class Log:
    def __init__(self, path):
        d = pickle.load(open(path, 'rb'))
        self.pose_t = [t for t, _ in d['poses']]
        self.poses = [r for _, r in d['poses']]
        self.status_t, self.status = zip(*d['status'])
        self.surv_t, self.surv = zip(*d['survivors'])
        self.img_t, self.img = zip(*d['images'])
        self.landed, self.plan = d['landed'], d['plan'] or []
        # (start, end, state) for every state of the mission
        self.phases = []
        for t, s in d['status']:
            if not self.phases or self.phases[-1][2] != s['state']:
                if self.phases:
                    self.phases[-1][1] = t
                self.phases.append([t, t, s['state']])
            self.phases[-1][1] = t
        self._smooth()
        # number the survivors in the order in which they were confirmed (the mission also counts false candidates)
        order = {}
        for ss in self.surv:
            for x in ss:
                if x['status'] not in (0, REJECTED):
                    order.setdefault(x['id'], len(order) + 1)
        for ss in self.surv:
            for x in ss:
                x['id'] = order.get(x['id'], 0)
        self.falls = [self._fall(k) for _, k in self.landed]       # (kit name, release time, touchdown time)

    def _fall(self, kit):
        name = KITS[kit['bay'] - 1]
        for t, row in zip(self.pose_t, self.poses):
            if row[UAV][2] - row[name][2] > 0.1 and t > self.pose_t[0] + 5:
                return name, t, t + kit['fall_time']
        return name, self.pose_t[-1], self.pose_t[-1]

    def _smooth(self):
        """Low-passed UAV track: the camera follows this, so it glides."""
        p = np.array([r[UAV][:3] for r in self.poses])
        n = 31
        pad = np.pad(p, ((n, n), (0, 0)), mode='edge')
        k = np.hanning(2 * n + 1)
        self.track = np.stack([np.convolve(pad[:, i], k / k.sum(), 'valid') for i in range(3)], 1)

    def pose(self, name, t):
        i = min(max(bisect.bisect_right(self.pose_t, t), 1), len(self.pose_t) - 1)
        t0, t1 = self.pose_t[i - 1], self.pose_t[i]
        a, b = np.array(self.poses[i - 1][name]), np.array(self.poses[i][name])
        u = min(max((t - t0) / max(t1 - t0, 1e-6), 0), 1)
        if np.dot(a[3:], b[3:]) < 0:
            b[3:] = -b[3:]
        r = a + (b - a) * u
        r[3:] /= np.linalg.norm(r[3:])
        return r

    def smooth(self, t):
        return np.array([np.interp(t, self.pose_t, self.track[:, i]) for i in range(3)])

    @staticmethod
    def _at(ts, vs, t):
        return vs[max(bisect.bisect_right(ts, t) - 1, 0)]

    def status_at(self, t):
        return self._at(self.status_t, self.status, t)

    def survivors_at(self, t):
        return self._at(self.surv_t, self.surv, t) if t >= self.surv_t[0] else []

    def image_index(self, t):
        return max(bisect.bisect_right(self.img_t, t) - 1, 0)

    def phase(self, t):
        for p in self.phases:
            if p[0] <= t < p[1]:
                return p
        return self.phases[-1]


# ---------------------------------------------------------------------------------------------- Gazebo replay
def replay_world(px4_models, tmp):
    """The mission world with the moving parts as static models that are posed for every frame."""
    base = open(os.path.join(px4_models, 'x500_base', 'model.sdf')).read()
    drop = lambda tag, s: re.sub(r'<%s\b.*?</%s>' % (tag, tag), '', s, flags=re.S)  # noqa: E731
    rotors = ''
    for i in range(4):
        link = re.search(r'<link name="rotor_%d">.*?</link>' % i, base, flags=re.S).group(0)
        vis = ''.join(re.findall(r'<visual\b.*?</visual>', link, flags=re.S))
        rotors += ('<model name="rotor_%d"><static>true</static><link name="l">%s</link></model>\n' % (i, vis))
        rotors += ('<model name="disc_%d"><static>true</static><link name="l"><visual name="v"><cast_shadows>false'
                   '</cast_shadows><transparency>0.75</transparency><geometry><cylinder><radius>0.165</radius><length>'
                   '0.002</length></cylinder></geometry><material><ambient>.3 .3 .3 1</ambient><diffuse>.3 .3 .3 1'
                   '</diffuse></material></visual></link></model>\n' % i)
        base = base.replace(link, '')
    base = re.sub(r'<joint name="rotor_\d_joint".*?</joint>', '', base, flags=re.S)
    relief = open(os.path.join(PKG, 'models', 'x500_relief', 'model.sdf')).read()
    for name, text in (('replay_base', drop('sensor', base)),
                       ('replay_uav', drop('plugin', drop('sensor', relief)).replace('model://x500_base<',
                                                                                     'model://replay_base<'))):
        os.makedirs(os.path.join(tmp, name))
        open(os.path.join(tmp, name, 'model.sdf'), 'w').write(text)
        open(os.path.join(tmp, name, 'model.config'), 'w').write(
            '<?xml version="1.0"?><model><name>%s</name><sdf version="1.9">model.sdf</sdf></model>' % name)

    sdf = open(os.path.join(PKG, 'worlds', 'disaster_zone.sdf')).read()
    sdf = sdf.replace('<world name="disaster_zone">', '<world name="%s">' % WORLD)
    sdf = sdf.replace('<max_step_size>0.004<', '<max_step_size>0.01<')
    sdf = sdf.replace('model://x500_relief<', 'model://replay_uav<')
    for n in (UAV,) + KITS:
        sdf = sdf.replace('<name>%s</name>' % n, '<name>%s</name><static>true</static>' % n)
    for p in ('imu', 'air-pressure', 'magnetometer', 'navsat', 'scene-broadcaster'):
        sdf = re.sub(r'<plugin filename="gz-sim-%s-system"[^>]*?(/>|>.*?</plugin>)' % p, '', sdf, flags=re.S)
    cam = ('<model name="cam"><static>true</static><pose>-10 -10 10 0 0 0</pose><link name="l"><sensor name="c" type="camera">'
           '<topic>/replay/image</topic><always_on>1</always_on><update_rate>20</update_rate><camera><horizontal_fov>%g'
           '</horizontal_fov><image><width>%d</width><height>%d</height><anti_aliasing>8</anti_aliasing></image><clip>'
           '<near>0.1</near><far>900</far></clip></camera></sensor></link></model>\n' % (HFOV, W, H))
    path = os.path.join(tmp, 'replay.sdf')
    open(path, 'w').write(sdf.replace('</world>', rotors + cam + '</world>'))
    return path


class Gazebo:
    def __init__(self, px4_models):
        os.environ['GZ_PARTITION'] = 'render_video_%d' % os.getpid()     # never mixes with a running simulation
        os.environ.setdefault('GZ_IP', '127.0.0.1')
        from gz.msgs10.boolean_pb2 import Boolean
        from gz.msgs10.image_pb2 import Image
        from gz.msgs10.pose_v_pb2 import Pose_V
        from gz.msgs10.world_control_pb2 import WorldControl
        from gz.transport13 import Node
        self.Boolean, self.Pose_V, self.WorldControl = Boolean, Pose_V, WorldControl
        self.tmp = tempfile.mkdtemp(prefix='render_video_')
        world = replay_world(px4_models, self.tmp)
        env = dict(os.environ, **gpu_env())
        env['GZ_SIM_RESOURCE_PATH'] = ':'.join([self.tmp, os.path.join(PKG, 'models'), px4_models])
        self.proc = subprocess.Popen(['gz', 'sim', '-s', '--headless-rendering', '-v', '1', world], env=env,
                                     start_new_session=True)
        self.images = queue.Queue()
        self.node = Node()
        self.node.subscribe(Image, '/replay/image', lambda m: self.images.put(m.data))
        t0 = time.time()
        while time.time() - t0 < 90:
            self._step()
            try:
                self.images.get(timeout=1.0)
                break
            except queue.Empty:
                pass
        else:
            raise RuntimeError('Gazebo did not deliver an image')
        time.sleep(1.0)
        while not self.images.empty():
            self.images.get()

    def _call(self, service, req, kind):
        ok, _ = self.node.request('/world/%s/%s' % (WORLD, service), req, kind, self.Boolean, 2000)
        return ok

    def _step(self):
        req = self.WorldControl()
        req.pause, req.multi_step = True, 5        # 5 x 10 ms = one camera period
        return self._call('control', req, self.WorldControl)

    def frame(self, poses):
        """poses: {model: (x, y, z, qw, qx, qy, qz)} -> RGB image"""
        req = self.Pose_V()
        for name, p in poses.items():
            m = req.pose.add()
            m.name = name
            m.position.x, m.position.y, m.position.z = map(float, p[:3])
            o = m.orientation
            o.w, o.x, o.y, o.z = map(float, p[3:])
        for _ in range(5):
            if self._call('set_pose_vector', req, self.Pose_V) and self._step():
                try:
                    return np.frombuffer(self.images.get(timeout=5), np.uint8).reshape(H, W, 3).copy()
                except queue.Empty:
                    pass
        raise RuntimeError('Gazebo stopped answering')

    def close(self):
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        shutil.rmtree(self.tmp, ignore_errors=True)


def scene(log, t, eye, target, n):
    """Poses of everything that moves, at simulation time t; n = video frame number (propeller angle)."""
    uav = log.pose(UAV, t)
    q = tuple(uav[3:])
    out = {UAV: uav, 'cam': (*eye, *look_at(eye, target))}
    for k in KITS:
        out[k] = log.pose(k, t)
    flying = log.status_at(t)['state'] not in ('WAIT_FOR_PX4', 'ARMING', 'DONE')
    for i, (x, y, sign) in enumerate(ROTORS):
        a = sign * n * 1.9 if flying else 0.4 + i
        at = uav[:3] + qrot(q, (x, y, ROTOR_Z))
        out['rotor_%d' % i] = (*at, *qmul(q, (math.cos(a / 2), 0, 0, math.sin(a / 2))))
        disc = uav[:3] + qrot(q, (x, y, ROTOR_Z + 0.004)) if flying else (0, 0, -50)
        out['disc_%d' % i] = (*disc, *q)
    return out


# ---------------------------------------------------------------------------------------------- camera work
class Director:
    """Chooses the camera for every moment: chase view, or a view from the ground while a kit is dropped."""

    def __init__(self, log, azimuths):
        self.log, self.drops = log, []
        for a, b, s in log.phases:
            if s == 'DESCEND':
                self.drops.append([a, b, None])
            elif self.drops and s in DROP:
                self.drops[-1][1] = b
        for i, d in enumerate(self.drops):
            d[2] = math.radians(azimuths[i % len(azimuths)])

    def camera(self, t):
        for i, (a, b, az) in enumerate(self.drops):
            if a <= t < b and i < len(self.log.falls):
                # beside the hovering UAV; follows the kit down to the survivor
                name, t0, t1 = self.log.falls[i]
                hover = self.log.smooth(t0)
                az += 0.3 * ((t - a) / (b - a) - 0.5)
                eye = np.array([hover[0] + 4.8 * math.cos(az), hover[1] + 4.8 * math.sin(az),
                                self.log.smooth(min(t, t0))[2] + 1.6 - 4.8 * ease((t - t0) / (t1 - t0 + 0.8))])
                ts = np.linspace(-0.25, 0.25, 11)
                kit = np.mean([self.log.pose(name, t + d)[:3] for d in ts], axis=0)
                near = min(self.log.survivors_at(t1 + 1), key=lambda s: math.hypot(s['x'] - hover[0], s['y'] - hover[1]))
                both = np.array([(kit[0] + near['x']) / 2, (kit[1] + near['y']) / 2, 0.7])
                return eye, kit + (both - kit) * ease((t - t0 - 0.3) / (t1 - t0))
        p = self.log.smooth(t)
        low = 1 - ease((p[2] - 2) / 9)                     # close and flat near the ground, higher in flight
        yaw = math.radians(205) + 0.5 * math.sin(t / 23.0)
        dist, pitch = 4.3 - 0.9 * low, 0.50 - 0.24 * low
        eye = p + dist * np.array([math.cos(yaw) * math.cos(pitch), math.sin(yaw) * math.cos(pitch), math.sin(pitch)])
        ahead = np.array([math.cos(yaw), math.sin(yaw), 0]) * -0.8
        return eye, p + ahead + np.array([0, 0, 0.1])


def orbit(u, start=-125, sweep=28):
    a = math.radians(start + sweep * u)
    return np.array([40 + 72 * math.cos(a), 72 * math.sin(a), 34.0]), np.array([38.0, 0, 0])


# ---------------------------------------------------------------------------------------------- overlays
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf'
_fonts = {}


def font(size, bold=False):
    key = (size, bold)
    if key not in _fonts:
        _fonts[key] = ImageFont.truetype(FONT % ('-Bold' if bold else ''), size)
    return _fonts[key]


def blend(img, rgba, x, y, alpha=1.0):
    h, w = rgba.shape[:2]
    a = rgba[:, :, 3:].astype(np.float32) * (alpha / 255)
    roi = img[y:y + h, x:x + w]
    roi[:] = (roi * (1 - a) + rgba[:, :, :3] * a).astype(np.uint8)


def panel(w, h, alpha=205):
    im = Pil.new('RGBA', (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, w - 1, h - 1), 14, fill=PANEL + (alpha,))
    return im, d


class Overlay:
    MAP = (-12.0, 82.0, -37.0, 37.0)        # x_min, x_max, y_min, y_max of the map [m]
    MAP_W = 520

    def __init__(self, log, top_down, metres_per_px):
        self.log, self.cache = log, {}
        x0, x1, y0, y1 = self.MAP
        s = 1 / metres_per_px                # the top-down picture is centred on the map, x right, y up
        cw, ch = int((x1 - x0) * s), int((y1 - y0) * s)
        crop = top_down[(H - ch) // 2:(H + ch) // 2, (W - cw) // 2:(W + cw) // 2]
        self.map_h = round(self.MAP_W * ch / cw)
        self.map = (cv2.resize(crop, (self.MAP_W, self.map_h), interpolation=cv2.INTER_AREA) * 0.8).astype(np.uint8)
        self.t0 = next(p[0] for p in log.phases if p[2] == 'TAKEOFF')

    def once(self, name, key, make):
        if self.cache.get(name, (None,))[0] != key:
            self.cache[name] = (key, np.array(make()))
        return self.cache[name][1]

    def px(self, x, y, s=1):
        x0, x1, y0, y1 = self.MAP
        return (s * (x - x0) / (x1 - x0) * self.MAP_W, s * (y1 - y) / (y1 - y0) * self.map_h)

    def draw(self, img, t, speed):
        log = self.log
        st = log.status_at(t)
        head, text, _ = STATES.get(st['state'], (st['state'].title(), '', 1))
        found = [s for s in log.survivors_at(t) if s['status'] not in (0, REJECTED)]

        # heading, top left
        clock = int(t - self.t0)
        key = (head, text, clock, speed)

        def heading():
            im, d = panel(900, 150)
            d.rectangle((0, 24, 7, 126), fill=ORANGE)
            d.text((34, 20), head, font=font(44, True), fill=INK)
            d.text((34, 88), text, font=font(26), fill=MUTED)
            d.text((870, 30), '%d:%02d' % divmod(max(clock, 0), 60), font=font(30, True), fill=INK, anchor='ra')
            return im
        blend(img, self.once('head', key, heading), 40, 40)
        if speed != 1:
            def tag():
                im, d = panel(250, 48)
                d.text((125, 24), 'Slow motion' if speed < 1 else 'Speed x%g' % speed, font=font(24, True), fill=CYAN,
                       anchor='mm')
                return im
            blend(img, self.once('tag', speed, tag), 40, 204)

        # what the UAV sees, top right
        i = log.image_index(t)

        def feed():
            pic = cv2.imdecode(np.frombuffer(log.img[i], np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]
            im, d = panel(624, 516)
            im.paste(Pil.fromarray(cv2.resize(pic, (600, 450), interpolation=cv2.INTER_AREA)), (12, 54))
            d.text((16, 12), "Drone's camera with AI person detection", font=font(25, True), fill=INK)
            return im
        blend(img, self.once('feed', i, feed), W - 664, 40)

        # map, bottom left
        def mapview():
            k = 2
            im = Pil.fromarray(self.map).resize((self.MAP_W * k, self.map_h * k))
            d = ImageDraw.Draw(im)
            if len(log.plan) > 1:
                d.line([self.px(*p, k) for p in log.plan], fill=(225, 225, 225), width=2)
            a, b = bisect.bisect_left(log.pose_t, self.t0), bisect.bisect_right(log.pose_t, t)
            pts = [self.px(*r[UAV][:2], k) for r in log.poses[a:b:6]]
            if len(pts) > 1:
                d.line(pts, fill=CYAN, width=6, joint='curve')
            hx, hy = self.px(0, 0, k)
            d.text((hx, hy + 18), 'Base', font=font(30, True), fill=INK, anchor='ma', stroke_width=3, stroke_fill=PANEL)
            for s in found:
                x, y = self.px(s['x'], s['y'], k)
                c = GREEN if s['status'] == DELIVERED else ORANGE
                d.ellipse((x - 19, y - 19, x + 19, y + 19), fill=c, outline=INK, width=3)
                d.text((x, y), str(s['id']), font=font(24, True), fill=PANEL, anchor='mm')
            x, y = self.px(*log.pose(UAV, t)[:2], k)
            d.polygon([(x + 22, y), (x - 15, y - 15), (x - 7, y), (x - 15, y + 15)], fill=INK, outline=PANEL)
            out, d = panel(self.MAP_W + 24, self.map_h + 66)
            out.paste(im.resize((self.MAP_W, self.map_h), Pil.LANCZOS), (12, 12))
            y = self.map_h + 39
            d.ellipse((16, y - 9, 34, y + 9), fill=ORANGE)
            d.text((44, y), 'Survivor found', font=font(22), fill=INK, anchor='lm')
            d.ellipse((256, y - 9, 274, y + 9), fill=GREEN)
            d.text((284, y), 'Medical kit delivered', font=font(22), fill=INK, anchor='lm')
            return out
        mp = self.once('map', (int(t * 5), tuple((s['id'], s['status']) for s in found)), mapview)
        blend(img, mp, 40, H - 40 - mp.shape[0])

        # counters, bottom right
        key = (len(found), st['delivered'], round(st['alt']))

        def counters():
            im, d = panel(624, 132)
            for x, v, label in ((104, str(key[0]), 'Survivors found'), (320, '%d / 3' % key[1], 'Kits delivered'),
                                (526, '%d m' % max(key[2], 0), 'Height')):
                d.text((x, 48), v, font=font(46, True), fill=INK, anchor='mm')
                d.text((x, 102), label, font=font(22), fill=MUTED, anchor='mm')
            return im
        blend(img, self.once('count', key, counters), W - 664, H - 172)

        # latest geotag, above the counters
        for ts, kit in log.landed:
            if 0 <= t - ts < 7:
                tgt = min(log.survivors_at(t), key=lambda s: math.hypot(s['x'] - kit['x'], s['y'] - kit['y']))
                gap = math.hypot(tgt['x'] - kit['x'], tgt['y'] - kit['y'])
                self._note(img, GREEN, 'Kit %d landed %.1f m from survivor %d' % (kit['bay'], gap, tgt['id']),
                           'GPS %.6f N, %.6f E' % (tgt['lat'], tgt['lon']), min(1, (t - ts) / .3))
                return
        new = [s for s in found if 0 <= t - self._first_seen(s['id']) < 7]
        if new:
            s = new[-1]
            self._note(img, ORANGE, 'Survivor %d located' % s['id'],
                       'GPS %.6f N, %.6f E' % (s['lat'], s['lon']), min(1, (t - self._first_seen(s['id'])) / .3))

    def _first_seen(self, sid):
        if not hasattr(self, 'first'):
            self.first = {}
            for ts, ss in zip(self.log.surv_t, self.log.surv):
                for s in ss:
                    if s['status'] not in (0, REJECTED):
                        self.first.setdefault(s['id'], ts)
        return self.first.get(sid, -1e9)

    def _note(self, img, colour, a, b, alpha):
        def make():
            im, d = panel(624, 104)
            d.rectangle((0, 18, 7, 86), fill=colour)
            d.text((30, 16), a, font=font(28, True), fill=INK)
            d.text((30, 60), b, font=font(23), fill=MUTED)
            return im
        blend(img, self.once('note', (a, b), make), W - 664, H - 292, alpha)


def title_card():
    im = Pil.new('RGBA', (W, H), (8, 14, 20, 110))
    d = ImageDraw.Draw(im)
    d.text((W / 2, 440), 'Autonomous Disaster-Relief Drone', font=font(84, True), fill=INK, anchor='mm')
    d.text((W / 2, 548), 'Finds flood survivors and drops medical kits without a pilot', font=font(38), fill=INK,
           anchor='mm')
    d.text((W / 2, 1010), 'Simulated flight  |  PX4 autopilot, Gazebo, ROS 2, YOLO', font=font(26), fill=MUTED, anchor='mm')
    return np.array(im)


def end_card(log, flight_s):
    last = [s for s in log.surv[-1] if s['status'] not in (0, REJECTED)]
    gaps = []
    for _, k in log.landed:
        gaps.append(min(math.hypot(s['x'] - k['x'], s['y'] - k['y']) for s in last))
    im = Pil.new('RGBA', (W, H), (8, 14, 20, 150))
    d = ImageDraw.Draw(im)
    d.text((W / 2, 250), 'Mission complete', font=font(76, True), fill=INK, anchor='mm')
    cells = ((str(len(last)), 'survivors found'), ('%d of 3' % len(log.landed), 'medical kits delivered'),
             ('%.1f m' % max(gaps or [0]), 'farthest kit from its survivor'), ('%d:%02d' % divmod(int(flight_s), 60), 'flight time'))
    for i, (v, label) in enumerate(cells):
        x = W / 2 + (i - 1.5) * 440
        d.text((x, 480), v, font=font(80, True), fill=GREEN, anchor='mm')
        d.text((x, 560), label, font=font(26), fill=INK, anchor='mm')
    d.text((W / 2, 760), 'Every survivor\'s GPS position is saved for the rescue teams.', font=font(34), fill=INK, anchor='mm')
    d.text((W / 2, 1010), 'Simulated flight  |  PX4 autopilot, Gazebo, ROS 2, YOLO', font=font(26), fill=MUTED, anchor='mm')
    return np.array(im)


# ---------------------------------------------------------------------------------------------- video
def find_ffmpeg():
    exe = shutil.which('ffmpeg')
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        sys.exit('ffmpeg not found: sudo apt install ffmpeg')


def timeline(log):
    """[(kind, sim time or 0..1, playback speed)] with one entry per video frame."""
    start = next(p[0] for p in log.phases if p[2] == 'TAKEOFF')
    end = next(p[1] for p in reversed(log.phases) if p[2] == 'LAND')
    frames = [('title', i / (TITLE_S * FPS), 1) for i in range(int(TITLE_S * FPS))]
    t, v = start - 1.5, 1.0
    while t < end + 1.0:
        p = log.phase(t)
        target = STATES.get(p[2], ('', '', 1.0))[2]
        if any(t0 - 0.3 < t < t1 + 0.2 for _, t0, t1 in log.falls):
            target = 0.4                                # slow motion while the kit falls
        v += (target - v) * 0.12                        # glide between playback speeds
        frames.append(('fly', t, target))
        t += v / FPS
    frames += [('end', i / (END_S * FPS), 1) for i in range(int(END_S * FPS))]
    return frames, start, end


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('log')
    ap.add_argument('out')
    ap.add_argument('--stills', type=int, default=0, help='write N evenly spaced frames as PNG into OUT instead')
    ap.add_argument('--range', type=float, nargs=2, help='only this part of the video [s]')
    ap.add_argument('--drop-azimuth', type=float, nargs='+', default=[-120],
                    help='side from which each drop is filmed [deg, 0 = east, 90 = north]')
    ap.add_argument('--crf', type=int, default=20)
    ap.add_argument('--px4-dir', default=os.environ.get('PX4_DIR', os.path.expanduser('~/PX4-Autopilot')))
    a = ap.parse_args()

    log = Log(a.log)
    frames, start, end = timeline(log)
    total = len(frames)
    todo = range(total)
    if a.range:
        todo = range(int(a.range[0] * FPS), min(int(a.range[1] * FPS), total))
    if a.stills:
        todo = [todo[int((i + 0.5) * len(todo) / a.stills)] for i in range(a.stills)]
        os.makedirs(a.out, exist_ok=True)
    print('video: %.0f s, %d of %d frames to render' % (total / FPS, len(todo), total), flush=True)
    ffmpeg = None if a.stills else find_ffmpeg()
    gz = Gazebo(os.path.join(a.px4_dir, 'Tools', 'simulation', 'gz', 'models'))
    enc = None
    try:
        x0, x1, y0, y1 = Overlay.MAP
        cx, cy, alt = (x0 + x1) / 2, (y0 + y1) / 2, 160.0
        s = math.sqrt(0.5)
        still = scene(log, start - 2, (cx, cy, alt), (cx, cy, 0), 0)
        # straight down with east to the right and north up
        still['cam'] = (cx, cy, alt, *qmul((s, 0, 0, s), (s, 0, s, 0)))
        for _ in range(3):
            top = gz.frame(still)
        over = Overlay(log, top, 2 * alt * math.tan(HFOV / 2) / W)
        director = Director(log, a.drop_azimuth)
        cards = {'title': title_card(), 'end': end_card(log, end - start)}
        if ffmpeg:
            enc = subprocess.Popen(
                [ffmpeg, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (W, H),
                 '-r', str(FPS), '-i', '-', '-vf', 'scale=out_color_matrix=bt709:out_range=tv,format=yuv420p',
                 '-c:v', 'libx264', '-preset', 'medium', '-crf', str(a.crf), '-profile:v', 'high', '-level', '4.1',
                 '-maxrate', '16M', '-bufsize', '24M', '-g', str(2 * FPS), '-colorspace', 'bt709',
                 '-color_primaries', 'bt709', '-color_trc', 'bt709', '-movflags', '+faststart', a.out],
                stdin=subprocess.PIPE)
        t_wall = time.time()
        for done, n in enumerate(todo):
            kind, t, speed = frames[n]
            if kind == 'fly':
                eye, target = director.camera(t)
                img = gz.frame(scene(log, t, eye, target, n))
                over.draw(img, t, speed)
            else:
                eye, target = orbit(t, *((-125, 28) if kind == 'title' else (-60, 28)))
                img = gz.frame(scene(log, start - 2 if kind == 'title' else end + 2, eye, target, n))
                blend(img, cards[kind], 0, 0, ease(t * 6))
            # fade at the start and end of the video and between its three parts
            edge = min([n, total - 1 - n] + [abs(n - c) for c in (int(TITLE_S * FPS), total - int(END_S * FPS))])
            if edge < FADE_S * FPS:
                img = (img * ease(edge / (FADE_S * FPS))).astype(np.uint8)
            if enc:
                enc.stdin.write(img.tobytes())
            else:
                Pil.fromarray(img).save(os.path.join(a.out, '%05d_%s.png' % (n, kind)))
            if done % 300 == 299:
                r = (done + 1) / (time.time() - t_wall)
                print('%d/%d frames, %.1f fps, %.0f s left' % (done + 1, len(todo), r, (len(todo) - done) / r), flush=True)
        if enc:
            enc.stdin.close()
            if enc.wait():
                sys.exit('ffmpeg failed')
        print('wrote', a.out, flush=True)
    finally:
        gz.close()
    os._exit(0)     # gz-transport threads do not always stop cleanly


if __name__ == '__main__':
    main()
