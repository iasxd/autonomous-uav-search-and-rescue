#!/usr/bin/env python3
"""YOLO human detection + geolocation on the UAV's downward camera.

Subscribes
  /uav/camera/image_raw            sensor_msgs/Image (Gazebo camera via ros_gz_bridge)
  /uav/camera/camera_info          sensor_msgs/CameraInfo
  /fmu/out/vehicle_odometry        px4_msgs/VehicleOdometry (pose at capture time)
  /fmu/out/vehicle_local_position  px4_msgs/VehicleLocalPosition (GPS reference)
Publishes
  /uav/detections                  vision_msgs/Detection2DArray
      bbox in pixels; results[0].pose.pose.position = geolocated WORLD (ENU/map) point
      (NaN when the ray could not be projected, e.g. excessive tilt)
  /uav/detections/world            geometry_msgs/PoseArray (map frame) for RViz
  /uav/detections/image            sensor_msgs/Image (bgr8) annotated feed
"""
import math
import os
import threading
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Pose, PoseArray
from px4_msgs.msg import VehicleLocalPosition, VehicleOdometry
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

from .common import PX4_QOS_SUB, SENSOR_QOS, OdometryBuffer, Px4Subscriber, finite, spin
from .geometry import DownCamera, ned_to_enu, ned_to_geo, quat_to_euler, tilt_angle

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


def image_to_bgr(msg):
    enc = msg.encoding.lower()
    ch = 4 if enc in ('rgba8', 'bgra8') else (1 if enc in ('mono8', '8uc1') else 3)
    buf = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
    img = buf[:, :msg.width * ch].reshape(msg.height, msg.width, ch)
    if enc == 'rgb8':
        return img[:, :, ::-1].copy()
    if enc == 'rgba8':
        return img[:, :, 2::-1].copy()
    if enc == 'bgra8':
        return img[:, :, :3].copy()
    if ch == 1:
        return np.repeat(img, 3, axis=2)
    return img.copy()


def bgr_to_image(img, header):
    msg = Image()
    msg.header = header
    msg.height, msg.width = img.shape[:2]
    msg.encoding = 'bgr8'
    msg.step = msg.width * 3
    msg.data = img.tobytes()
    return msg


class HumanDetector(Node):
    def __init__(self):
        super().__init__('human_detector')
        p = self.declare_parameter
        p('model', 'relief_person_yolov8n.pt')   # fine-tuned for aerial views (tools/train_detector.py)
        p('fallback_model', 'yolov8n.pt')        # stock COCO model if the fine-tuned weights are missing
        p('device', 'auto')                      # 'auto' = first CUDA GPU if available, else CPU
        p('confidence', 0.25)
        p('iou', 0.45)
        p('image_size', 960)
        p('rate_hz', 4.0)
        p('person_class_id', 0)
        p('min_box_px', 6)
        p('target_height', 0.8)          # height above ground of the bbox centre [m]
        p('home_enu', [0.0, 0.0, 0.28])  # world position of the PX4 local origin (base_link at boot)
        p('camera_lever_arm_frd', [0.25, 0.0, 0.03])
        p('camera_hfov', 1.3)            # used until CameraInfo arrives
        p('max_tilt_deg', 25.0)
        p('publish_annotated', True)
        p('image_topic', '/uav/camera/image_raw')
        p('camera_info_topic', '/uav/camera/camera_info')
        p('odometry_topic', '')          # '' = auto-detect PX4 topic name (versioned since PX4 1.16)
        p('local_position_topic', '')
        p('weights_dir', '~/.cache/disaster_relief_uav/weights')
        g = lambda n: self.get_parameter(n).value  # noqa: E731

        self.conf = float(g('confidence'))
        self.iou = float(g('iou'))
        self.imgsz = int(g('image_size'))
        self.person_cls = int(g('person_class_id'))
        self.min_box = int(g('min_box_px'))
        self.target_h = float(g('target_height'))
        self.home = tuple(float(v) for v in g('home_enu'))
        self.lever = tuple(float(v) for v in g('camera_lever_arm_frd'))
        self.hfov = float(g('camera_hfov'))
        self.max_tilt = math.radians(float(g('max_tilt_deg')))
        self.annotate = bool(g('publish_annotated'))
        self.device = self._resolve_device(str(g('device')))
        if cv2 is None:
            raise RuntimeError('OpenCV (cv2) is required: pip install opencv-python  (see setup/install_dependencies.sh)')

        self.model = self._load_model(str(g('model')), str(g('fallback_model')),
                                      os.path.expanduser(str(g('weights_dir'))))
        self.cam = None
        self.odom = OdometryBuffer()
        self.ref = None  # (lat, lon, alt)
        self.lock = threading.Lock()
        self.latest_img = None
        self.processed_stamp = None
        self.fps = 0.0
        self.n_frames = 0
        self.n_people = 0

        self.create_subscription(Image, g('image_topic'), self._on_image, SENSOR_QOS)
        self.create_subscription(CameraInfo, g('camera_info_topic'), self._on_info, SENSOR_QOS)
        self._px4_subs = [
            Px4Subscriber(self, VehicleOdometry, 'vehicle_odometry', self._on_odom, PX4_QOS_SUB,
                          explicit=str(g('odometry_topic'))),
            Px4Subscriber(self, VehicleLocalPosition, 'vehicle_local_position', self._on_local, PX4_QOS_SUB,
                          explicit=str(g('local_position_topic')))]
        self.pub_det = self.create_publisher(Detection2DArray, '/uav/detections', 10)
        self.pub_world = self.create_publisher(PoseArray, '/uav/detections/world', 10)
        self.pub_img = self.create_publisher(Image, '/uav/detections/image', SENSOR_QOS)
        # Inference runs in its own thread, so odometry keeps flowing (and keeps its receive times) meanwhile.
        self.period = 1.0 / float(g('rate_hz'))
        self.new_image = threading.Event()
        self.running = True
        self.worker = threading.Thread(target=self._work, daemon=True)
        self.worker.start()
        self.get_logger().info('Human detector ready (model=%s, device=%s, conf>=%.2f, %0.1f Hz)'
                               % (g('model'), self.device, self.conf, g('rate_hz')))

    # ------------------------------------------------------------ inputs
    @staticmethod
    def _resolve_device(device):
        if device != 'auto':
            return device
        try:
            import torch
            return '0' if torch.cuda.is_available() else 'cpu'
        except ImportError:
            return 'cpu'

    def _find_weights(self, name, weights_dir):
        """Path for a model name: explicit path, this package's weights/, or the download cache."""
        name = os.path.expanduser(name)
        if os.sep in name:
            return name if os.path.exists(name) else None
        try:
            from ament_index_python.packages import get_package_share_directory
            shipped = os.path.join(get_package_share_directory('disaster_relief_uav'), 'weights', name)
            if os.path.exists(shipped):
                return shipped
        except Exception:  # noqa: BLE001  (not installed as a package, e.g. in tests)
            pass
        os.makedirs(weights_dir, exist_ok=True)
        cached = os.path.join(weights_dir, name)
        if os.path.exists(cached) or name.startswith(('yolov', 'yolo11', 'yolo12')):
            return cached             # stock Ultralytics names are downloaded to the cache on first use
        return None

    def _load_model(self, name, fallback, weights_dir):
        try:
            from ultralytics import YOLO
        except ImportError as e:  # pragma: no cover
            raise RuntimeError('ultralytics is not installed: pip install ultralytics '
                               '(see setup/install_dependencies.sh)') from e
        path = self._find_weights(name, weights_dir)
        if path is None:
            self.get_logger().warn(
                "YOLO weights '%s' not found; falling back to '%s'. The stock COCO model detects people "
                'poorly from above: train the aerial model with tools/make_detector_dataset.py and '
                'tools/train_detector.py.' % (name, fallback))
            path = self._find_weights(fallback, weights_dir)
        self.get_logger().info('Loading YOLO model %s on device %s...' % (path, self.device))
        model = YOLO(path)
        # warm-up so the first real frame is not slow
        model.predict(np.zeros((self.imgsz, self.imgsz, 3), np.uint8), imgsz=self.imgsz, device=self.device,
                      verbose=False)
        return model

    def _on_odom(self, msg):
        # receive time on the (sim) clock maps PX4's time base onto the image stamps
        self.odom.add(msg, self.get_clock().now().nanoseconds // 1000)

    def _on_image(self, msg):
        with self.lock:
            self.latest_img = msg
        self.new_image.set()

    def _on_info(self, msg):
        if self.cam is None or self.cam.width != msg.width:
            k = msg.k
            if k[0] > 0:
                self.cam = DownCamera(msg.width, msg.height, self.hfov, self.lever, fx=k[0], fy=k[4], cx=k[2], cy=k[5])
                self.get_logger().info('Camera intrinsics %dx%d fx=%.1f fy=%.1f (HFOV %.1f deg)'
                                       % (msg.width, msg.height, k[0], k[4], math.degrees(self.cam.hfov)))

    def _on_local(self, msg):
        if msg.xy_global and finite(msg.ref_lat, msg.ref_lon):
            self.ref = (msg.ref_lat, msg.ref_lon, msg.ref_alt)

    # ---------------------------------------------------------- pipeline
    def _work(self):
        due = 0.0
        while self.running and rclpy.ok():
            if not self.new_image.wait(0.5):
                continue
            time.sleep(max(0.0, due - time.monotonic()))
            due = time.monotonic() + 0.95 * self.period
            self.new_image.clear()
            try:
                self._process()
            except Exception as e:  # noqa: BLE001  (keep detecting; publishing also fails during shutdown)
                if self.running and rclpy.ok():
                    self.get_logger().error('detection failed: %s' % e)

    def _process(self):
        with self.lock:
            msg = self.latest_img
        if msg is None or msg.header.stamp == self.processed_stamp:
            return
        self.processed_stamp = msg.header.stamp
        if self.cam is None:
            self.cam = DownCamera(msg.width, msg.height, self.hfov, self.lever)
        t0 = time.monotonic()
        frame = image_to_bgr(msg)
        result = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, iou=self.iou,
                                    classes=[self.person_cls], device=self.device, verbose=False)[0]
        stamp_us = msg.header.stamp.sec * 1_000_000 + msg.header.stamp.nanosec // 1000
        state = self.odom.lookup(stamp_us)

        dets = Detection2DArray()
        dets.header = msg.header
        dets.header.frame_id = 'camera_link'
        world = PoseArray()
        world.header.stamp = msg.header.stamp
        world.header.frame_id = 'map'
        annotations = []
        tilt_ok = False
        alt = float('nan')
        if state is not None:
            pos, q, _vel = state
            tilt_ok = tilt_angle(q) <= self.max_tilt
            alt = self.home[2] - pos[2]

        boxes = result.boxes
        for i in range(len(boxes)):
            x1, y1, x2, y2 = (float(v) for v in boxes.xyxy[i].tolist())
            score = float(boxes.conf[i])
            if min(x2 - x1, y2 - y1) < self.min_box:
                continue
            u, v = (x1 + x2) / 2, (y1 + y2) / 2
            enu = None
            if state is not None and tilt_ok:
                plane_z = self.home[2] - self.target_h  # NED z of the plane target_h above ground
                hit = self.cam.pixel_to_plane(u, v, pos, q, plane_z)
                if hit is not None:
                    enu = ned_to_enu((hit[0], hit[1], self.home[2]), self.home)
                    enu = (enu[0], enu[1], 0.0)
            d = Detection2D()
            d.header = dets.header
            d.bbox.center.position.x = u
            d.bbox.center.position.y = v
            d.bbox.size_x = x2 - x1
            d.bbox.size_y = y2 - y1
            h = ObjectHypothesisWithPose()
            h.hypothesis.class_id = 'person'
            h.hypothesis.score = score
            if enu is not None:
                h.pose.pose.position.x, h.pose.pose.position.y, h.pose.pose.position.z = enu
                h.pose.pose.orientation.w = 1.0
                pose = Pose()
                pose.position.x, pose.position.y = enu[0], enu[1]
                pose.orientation.w = 1.0
                world.poses.append(pose)
            else:
                h.pose.pose.position.x = h.pose.pose.position.y = h.pose.pose.position.z = float('nan')
            d.results.append(h)
            d.id = str(i)
            dets.detections.append(d)
            annotations.append(((x1, y1, x2, y2), score, enu))

        self.pub_det.publish(dets)
        self.pub_world.publish(world)
        dt = time.monotonic() - t0
        self.fps = 0.8 * self.fps + 0.2 * (1.0 / max(dt, 1e-3)) if self.n_frames else 1.0 / max(dt, 1e-3)
        self.n_frames += 1
        self.n_people += len(annotations)
        if self.annotate and self.pub_img.get_subscription_count() > 0:
            self.pub_img.publish(bgr_to_image(self._draw(frame, annotations, state, alt, tilt_ok), msg.header))

    def _draw(self, img, annotations, state, alt, tilt_ok):
        h, w = img.shape[:2]
        cv2.drawMarker(img, (w // 2, h // 2), (255, 255, 255), cv2.MARKER_CROSS, 24, 1)
        for (x1, y1, x2, y2), score, enu in annotations:
            colour = (0, 0, 255) if enu is not None else (0, 200, 255)
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), colour, 2)
            label = 'person %.2f' % score
            if enu is not None:
                label += '  E%.1f N%.1f' % (enu[0], enu[1])
                if self.ref is not None:
                    lat, lon = ned_to_geo(enu[1] - self.home[1], enu[0] - self.home[0], self.ref[0], self.ref[1])
                    label2 = '%.6f, %.6f' % (lat, lon)
                    cv2.putText(img, label2, (int(x1), int(y2) + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1,
                                cv2.LINE_AA)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(img, (int(x1), int(y1) - th - 6), (int(x1) + tw + 4, int(y1)), colour, -1)
            cv2.putText(img, label, (int(x1) + 2, int(y1) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                        cv2.LINE_AA)
        hud = 'YOLO %.1f fps | persons: %d' % (self.fps, len(annotations))
        if state is not None:
            roll, pitch, yaw = quat_to_euler(state[1])
            hud += ' | alt %.1f m | yaw %.0f | tilt %.1f deg%s' % (
                alt, math.degrees(yaw), math.degrees(tilt_angle(state[1])), '' if tilt_ok else ' (too high)')
        else:
            hud += ' | no PX4 odometry'
        cv2.rectangle(img, (0, 0), (w, 24), (0, 0, 0), -1)
        cv2.putText(img, hud, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
        return img


def main(args=None):
    rclpy.init(args=args)
    node = HumanDetector()
    try:
        spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.running = False
        node.worker.join(2.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
