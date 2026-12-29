#!/usr/bin/env python3
"""Generate an auto-labelled aerial person-detection dataset from the simulator.

COCO-trained YOLO barely recognises people seen from straight above (a standing person
is a 15-25 px head-and-shoulders blob at 15 m). This tool renders the real disaster
world from the UAV camera's point of view and labels every person in the frame. It uses
Gazebo's bounding-box camera, so the boxes are exact and account for occlusion. The
output trains a detector with tools/train_detector.py.

For each sample the tool:
  * places 10 labelled people (the 5 Fuel person models, some lying down as injured
    victims) at random poses across the map: open ground, roads, rubble, near buildings
    and under trees;
  * places a floating camera rig with the UAV camera's intrinsics, at 7-22 m altitude,
    random heading and +-12 deg tilt;
  * waits for the next rendered frame (the simulation runs in real time) and saves the RGB frame plus YOLO-format labels.
About 15 % of the frames contain no one (hard negatives: debris, cars, tents...).

  python3 tools/make_detector_dataset.py [-n 1500] [--out ~/.cache/disaster_relief_uav/dataset]

Needs: Gazebo Harmonic with python bindings (ROS 2 Jazzy: source /opt/ros/jazzy/setup.bash),
and the Fuel person models in the local cache (setup/install_dependencies.sh downloads them).
"""
import argparse
import math
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
WORLD = 'disaster_zone'
sys.path.insert(0, os.path.join(PKG, 'launch'))
from disaster_relief_launch_common import gpu_env  # noqa: E402

PEOPLE = ['villager_man_white', 'villager_man_blue', 'villager_man_orange', 'villager_woman_red',
          'villager_woman_green', 'villager_sitting']
N_PEOPLE = 12
LABEL = 1                     # gz semantic label of people (class 0 in the YOLO dataset)
AREA = (-25.0, 95.0, -45.0, 45.0)
WIDTH, HEIGHT, HFOV = 960, 720, 1.3

RIG = """
    <model name="dataset_rig">
      <pose>0 0 20 0 0 0</pose>
      <link name="link">
        <gravity>false</gravity>
        <inertial><mass>1.0</mass><inertia><ixx>0.01</ixx><iyy>0.01</iyy><izz>0.01</izz></inertia></inertial>
        <sensor name="rgb" type="camera">
          <pose>0 0 0 0 1.5707963 0</pose>
          <topic>/dataset/image</topic>
          <always_on>1</always_on><update_rate>15</update_rate>
          <camera>
            <horizontal_fov>{hfov}</horizontal_fov>
            <image><width>{w}</width><height>{h}</height><format>R8G8B8</format></image>
            <clip><near>0.1</near><far>600</far></clip>
            <noise><type>gaussian</type><mean>0.0</mean><stddev>0.004</stddev></noise>
          </camera>
        </sensor>
        <sensor name="boxes" type="boundingbox_camera">
          <pose>0 0 0 0 1.5707963 0</pose>
          <topic>/dataset/boxes</topic>
          <always_on>1</always_on><update_rate>15</update_rate>
          <camera>
            <box_type>2d</box_type>
            <horizontal_fov>{hfov}</horizontal_fov>
            <image><width>{w}</width><height>{h}</height></image>
            <clip><near>0.1</near><far>600</far></clip>
          </camera>
        </sensor>
      </link>
    </model>
"""


def dataset_world(src, heldout=False):
    """The real world minus the UAV/packages, with labelled people and the camera rig.

    heldout: keep the mission's survivors at their real poses (labelled) instead of adding
    randomly placed people. Gives a test set from placements the detector never saw.
    """
    sdf = open(src).read()
    blocks = re.findall(r'\s*<include>.*?</include>', sdf, flags=re.S)
    for b in blocks:
        if 'model://x500_relief' in b or 'model://medkit' in b:
            sdf = sdf.replace(b, '', 1)
        elif '<name>survivor_' in b:
            labelled = b.replace('</include>', '  <plugin filename="gz-sim-label-system" '
                                 'name="gz::sim::systems::Label"><label>%d</label></plugin>\n    </include>' % LABEL)
            sdf = sdf.replace(b, labelled if heldout else '', 1)
    people = []
    if heldout:
        sdf = sdf.replace('</world>', RIG.format(hfov=HFOV, w=WIDTH, h=HEIGHT) + '</world>')
        return sdf, people
    for k in range(N_PEOPLE):
        model = PEOPLE[k % len(PEOPLE)]
        people.append((f'person_{k}', model))
        sdf = sdf.replace('</world>', f"""    <include>
      <uri>model://{model}</uri>
      <name>person_{k}</name>
      <pose>{-200 - 3 * k} 0 0 0 0 0</pose>
      <plugin filename="gz-sim-label-system" name="gz::sim::systems::Label"><label>{LABEL}</label></plugin>
    </include>
</world>""")
    sdf = sdf.replace('</world>', RIG.format(hfov=HFOV, w=WIDTH, h=HEIGHT) + '</world>')
    return sdf, people


def quat_rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = (math.cos(r / 2), math.sin(r / 2), math.cos(p / 2), math.sin(p / 2),
                              math.cos(y / 2), math.sin(y / 2))
    return (cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('-n', type=int, default=1500, help='number of frames')
    ap.add_argument('--out', default=os.path.expanduser('~/.cache/disaster_relief_uav/dataset'))
    ap.add_argument('--val', type=float, default=0.15, help='validation fraction')
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--min-box', type=float, default=5.0, help='drop boxes smaller than this (px)')
    ap.add_argument('--heldout', action='store_true',
                    help='test set: the mission survivors at their real poses, survey altitudes 12-18 m')
    a = ap.parse_args()

    from gz.msgs10.annotated_axis_aligned_2d_box_v_pb2 import AnnotatedAxisAligned2DBox_V
    from gz.msgs10.boolean_pb2 import Boolean
    from gz.msgs10.image_pb2 import Image
    from gz.msgs10.pose_v_pb2 import Pose_V
    from gz.transport13 import Node
    import cv2

    rnd = random.Random(a.seed)
    tmp = tempfile.mkdtemp(prefix='relief_dataset_')
    world_file = os.path.join(tmp, 'dataset_world.sdf')
    sdf, people = dataset_world(os.path.join(PKG, 'worlds', WORLD + '.sdf'), heldout=a.heldout)
    survivors = []
    if a.heldout:
        import yaml
        gt = yaml.safe_load(open(os.path.join(PKG, 'config', 'survivors_ground_truth.yaml')))
        survivors = [(s['x'], s['y']) for s in gt['survivors']]
        a.val = 1.0
    open(world_file, 'w').write(sdf)

    env = dict(os.environ)
    env['GZ_SIM_RESOURCE_PATH'] = os.pathsep.join(filter(None, [os.path.join(PKG, 'models'),
                                                                env.get('GZ_SIM_RESOURCE_PATH', '')]))
    env.setdefault('GZ_IP', '127.0.0.1')
    os.environ['GZ_IP'] = env['GZ_IP']
    env.update(gpu_env())
    log = open(os.path.join(tmp, 'gz.log'), 'w')
    # Make SIGTERM/SIGHUP run the cleanup below, so no orphaned server keeps serving the world.
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: sys.exit(1))
    # start_new_session: the server gets its own process group, so cleanup kills all of it.
    gz = subprocess.Popen(['gz', 'sim', '-s', '-r', '--headless-rendering', '-v', '2', world_file],
                          env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)

    node = Node()
    lock = threading.Lock()
    frames, boxes = {}, {}

    def stamp(m):
        return m.header.stamp.sec + 1e-9 * m.header.stamp.nsec

    def on_img(m):
        with lock:
            frames[stamp(m)] = m

    def on_box(m):
        with lock:
            boxes[stamp(m)] = m

    def listen(on):
        # The python request() blocks while holding the GIL; if image callbacks are pending, the
        # transport thread that would deliver the service reply waits for the GIL too and the
        # request times out. So camera topics are only subscribed while waiting for a frame.
        if on:
            node.subscribe(Image, '/dataset/image', on_img)
            node.subscribe(AnnotatedAxisAligned2DBox_V, '/dataset/boxes', on_box)
        else:
            node.unsubscribe('/dataset/image')
            node.unsubscribe('/dataset/boxes')

    listen(True)

    def set_poses(poses):
        """Move several models in one request: [(name, x, y, z, q_wxyz), ...]."""
        msg = Pose_V()
        for name, x, y, z, q in poses:
            p = msg.pose.add()
            p.name = name
            p.position.x, p.position.y, p.position.z = x, y, z
            p.orientation.w, p.orientation.x, p.orientation.y, p.orientation.z = q
        for _ in range(3):
            ok, _ = node.request(f'/world/{WORLD}/set_pose_vector', msg, Pose_V, Boolean, 3000)
            if ok:
                return True
        return False

    try:
        t0 = time.time()
        while True:                                   # wait until the camera renders
            with lock:
                if frames and boxes:
                    break
            if gz.poll() is not None or time.time() - t0 > 120:
                sys.exit('Gazebo did not start (log: %s)' % log.name)
            time.sleep(0.5)
        print('Gazebo up after %.0f s; generating %d frames into %s' % (time.time() - t0, a.n, a.out), flush=True)
        for split in ('train', 'val'):
            for kind in ('images', 'labels'):
                d = os.path.join(a.out, kind, split)
                shutil.rmtree(d, ignore_errors=True)
                os.makedirs(d)

        n_boxes = n_empty = 0
        last_stamp = -1.0
        i = 0
        while i < a.n:
            t_frame = time.time()
            # People: random poses, ~25 % lying down (not the sitting mannequin).
            pos, poses = [], []
            for name, model in people:
                x, y = rnd.uniform(AREA[0], AREA[1]), rnd.uniform(AREA[2], AREA[3])
                if pos and rnd.random() < 0.4:                     # small groups
                    px, py = rnd.choice(pos)
                    x, y = px + rnd.uniform(-4, 4), py + rnd.uniform(-4, 4)
                yaw = rnd.uniform(-math.pi, math.pi)
                if 'sitting' not in model and rnd.random() < 0.25:
                    q, z = quat_rpy(rnd.choice((-1, 1)) * math.pi / 2, 0, yaw), 0.15
                else:
                    q, z = quat_rpy(0, 0, yaw), 0.0
                poses.append((name, x, y, z, q))
                pos.append((x, y))
            if a.heldout:
                pos = survivors
            # Camera rig: above a random person (90 %) or anywhere (hard negatives).
            alt = rnd.uniform(12, 18) if a.heldout else rnd.uniform(7, 22)
            half_w = alt * math.tan(HFOV / 2)
            if rnd.random() < 0.9:
                px, py = rnd.choice(pos)
                cx, cy = px + rnd.uniform(-0.75, 0.75) * half_w, py + rnd.uniform(-0.55, 0.55) * half_w
            else:
                cx, cy = rnd.uniform(AREA[0], AREA[1]), rnd.uniform(AREA[2], AREA[3])
            tilt = math.radians(12)
            q = quat_rpy(rnd.uniform(-tilt, tilt), rnd.uniform(-tilt, tilt), rnd.uniform(-math.pi, math.pi))
            poses.append(('dataset_rig', cx, cy, alt, q))
            listen(False)
            ok = set_poses(poses)
            listen(True)
            if not ok:
                print('frame %d: set_pose_vector failed, retrying' % i, flush=True)
                continue
            if os.environ.get('DATASET_DEBUG'):
                print('  poses set %.2fs' % (time.time() - t_frame), flush=True)

            # The scene is static between pose changes, so the image and box messages need not
            # share a timestamp: any pair rendered after the poses were applied is consistent.
            with lock:
                last = max(list(frames) + list(boxes) + [last_stamp])
                frames.clear()
                boxes.clear()
            t0 = time.time()
            got = None
            while time.time() - t0 < 5 and got is None:
                time.sleep(0.03)
                with lock:
                    fi = [s for s in frames if s > last + 0.15]
                    bi = [s for s in boxes if s > last + 0.15]
                    if fi and bi:
                        got = frames[max(fi)], boxes[max(bi)]
                        last_stamp = max(max(fi), max(bi))
            if os.environ.get('DATASET_DEBUG'):
                print('  frame %d done %.2fs got=%s nimg=%d nbox=%d' % (i, time.time() - t_frame, got is not None,
                                                                   len(frames), len(boxes)), flush=True)
            if got is None:
                print('frame %d: no synchronised image/boxes, retrying' % i)
                continue
            img_msg, box_msg = got
            img = np.frombuffer(img_msg.data, np.uint8).reshape(img_msg.height, img_msg.width, 3)
            lines = []
            for ab in box_msg.annotated_box:
                if ab.label != LABEL:
                    continue
                x0, y0 = ab.box.min_corner.x, ab.box.min_corner.y
                x1, y1 = ab.box.max_corner.x, ab.box.max_corner.y
                x0, x1 = max(0.0, x0), min(float(WIDTH), x1)
                y0, y1 = max(0.0, y0), min(float(HEIGHT), y1)
                if x1 - x0 < a.min_box or y1 - y0 < a.min_box:
                    continue
                lines.append('0 %.6f %.6f %.6f %.6f' % ((x0 + x1) / 2 / WIDTH, (y0 + y1) / 2 / HEIGHT,
                                                        (x1 - x0) / WIDTH, (y1 - y0) / HEIGHT))
            split = 'val' if rnd.random() < a.val else 'train'
            name = 'relief_%05d' % i
            cv2.imwrite(os.path.join(a.out, 'images', split, name + '.jpg'), img[:, :, ::-1],
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
            with open(os.path.join(a.out, 'labels', split, name + '.txt'), 'w') as f:
                f.write('\n'.join(lines) + ('\n' if lines else ''))
            n_boxes += len(lines)
            n_empty += not lines
            i += 1
            if i % 100 == 0:
                print('  %d/%d frames, %d people boxes, %d empty frames' % (i, a.n, n_boxes, n_empty))

        with open(os.path.join(a.out, 'data.yaml'), 'w') as f:
            f.write('# generated by tools/make_detector_dataset.py\npath: %s\ntrain: images/train\n'
                    'val: images/val\nnames:\n  0: person\n' % a.out)
        print('Done: %d frames, %d person boxes, %d frames without people -> %s/data.yaml'
              % (a.n, n_boxes, n_empty, a.out))
    finally:
        try:
            os.killpg(gz.pid, signal.SIGTERM)
            gz.wait(10)
        except (subprocess.TimeoutExpired, ProcessLookupError):
            try:
                os.killpg(gz.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if os.environ.get('DATASET_DEBUG'):
            print('kept', tmp)
        else:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    main()
