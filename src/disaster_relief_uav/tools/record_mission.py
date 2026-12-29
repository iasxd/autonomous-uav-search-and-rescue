#!/usr/bin/env python3
"""Log one mission of a running simulation for tools/render_video.py (poses, YOLO frames, mission state).

    ./run_disaster_relief.sh gui:=false rviz:=false loop:=false      # terminal 1
    python3 src/disaster_relief_uav/tools/record_mission.py OUT.pkl  # terminal 2 (ROS + workspace sourced)

Stops by itself a few seconds after the UAV has landed. All times are simulation time.
"""
import os
import pickle
import sys
import threading
import time

os.environ.setdefault('GZ_IP', '127.0.0.1')
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from gz.msgs10.pose_v_pb2 import Pose_V  # noqa: E402
from gz.transport13 import Node as GzNode  # noqa: E402
from nav_msgs.msg import Path  # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy  # noqa: E402
from sensor_msgs.msg import Image  # noqa: E402

from disaster_relief_interfaces.msg import MissionStatus, PackageLanding, SurvivorArray  # noqa: E402

BEST_EFFORT = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
LATCHED = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
MODELS = ('x500_relief_0', 'medkit_1', 'medkit_2', 'medkit_3')


def main():
    out = sys.argv[1]
    log = {'poses': [], 'images': [], 'status': [], 'survivors': [], 'landed': [], 'plan': None}
    now = [0.0]
    lock = threading.Lock()

    def on_pose(m):
        t = m.header.stamp.sec + m.header.stamp.nsec * 1e-9
        row = {}
        for p in m.pose:
            if p.name in MODELS:
                a, q = p.position, p.orientation
                row[p.name] = (a.x, a.y, a.z, q.w, q.x, q.y, q.z)
        if row:
            with lock:
                now[0] = t
                log['poses'].append((t, row))

    gz = GzNode()
    gz.subscribe(Pose_V, '/world/disaster_zone/dynamic_pose/info', on_pose)

    rclpy.init()
    node = rclpy.create_node('mission_recorder')

    def on_image(m):
        img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
        ok, jpg = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        log['images'].append((m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, jpg.tobytes()))

    def on_status(m):
        log['status'].append((now[0], dict(state=m.state, detail=m.detail, progress=m.survey_progress,
                                           found=m.survivors_found, delivered=m.packages_delivered,
                                           alt=m.altitude_agl)))

    def on_survivors(m):
        log['survivors'].append((now[0], [dict(
            id=s.id, status=s.status, x=s.position.x, y=s.position.y, lat=s.latitude, lon=s.longitude,
            conf=s.confidence, hits=s.detection_count, err=s.delivery_error) for s in m.survivors]))

    def on_landed(m):
        log['landed'].append((now[0], dict(bay=m.bay, x=m.landed_position.x, y=m.landed_position.y,
                                           fall_time=m.fall_time, speed=m.impact_speed)))

    def on_plan(m):
        log['plan'] = [(p.pose.position.x, p.pose.position.y) for p in m.poses]

    node.create_subscription(Image, '/uav/detections/image', on_image, BEST_EFFORT)
    node.create_subscription(MissionStatus, '/uav/mission/status', on_status, 10)
    node.create_subscription(SurvivorArray, '/uav/survivors', on_survivors, LATCHED)
    node.create_subscription(PackageLanding, '/uav/payload/landed', on_landed, 10)
    node.create_subscription(Path, '/uav/path/planned', on_plan, LATCHED)

    done_at, last, state = None, time.time(), ''
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.1)
            if log['status'] and log['status'][-1][1]['state'] != state:
                state = log['status'][-1][1]['state']
                print('%7.1f s  %s  %s' % (now[0], state, log['status'][-1][1]['detail']), flush=True)
            if state == 'DONE':
                done_at = done_at or time.time()
                if time.time() - done_at > 4:
                    break
            if time.time() - last > 60:
                last = time.time()
                print('%7.1f s  %d poses, %d images' % (now[0], len(log['poses']), len(log['images'])), flush=True)
    except KeyboardInterrupt:
        pass
    with lock, open(out, 'wb') as f:
        pickle.dump(log, f)
    print('saved %s: %d poses, %d images, %d drops' % (out, len(log['poses']), len(log['images']), len(log['landed'])),
          flush=True)
    os._exit(0)     # gz-transport threads do not always stop cleanly


if __name__ == '__main__':
    main()
