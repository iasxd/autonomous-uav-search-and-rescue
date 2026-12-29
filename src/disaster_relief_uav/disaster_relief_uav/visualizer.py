#!/usr/bin/env python3
"""RViz visualisation for the disaster-relief mission.

Publishes
  TF  map -> base_link (from PX4 odometry), base_link -> camera_link (static)
  /uav/path/flown   nav_msgs/Path    actual trajectory
  /uav/markers      visualization_msgs/MarkerArray:
      search area, home, UAV body, camera ground footprint, survivors (colour = status,
      label = id / GPS / status), detections, packages, drop lines, mission HUD text
"""
import math

import rclpy
from disaster_relief_interfaces.msg import MissionStatus, PackageLanding, Survivor, SurvivorArray
from geometry_msgs.msg import Point, PoseArray, PoseStamped, TransformStamped
from nav_msgs.msg import Path
from px4_msgs.msg import VehicleOdometry
from rclpy.duration import Duration
from rclpy.node import Node
from std_msgs.msg import ColorRGBA
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

from .common import LATCHED, PX4_QOS_SUB, RELIABLE, Px4Subscriber, finite, spin
from .geometry import DownCamera, ned_to_enu, q_ned_frd_to_enu_flu

STATUS_STYLE = {  # status -> (r, g, b, label)
    Survivor.STATUS_CONFIRMED: (1.0, 0.15, 0.15, 'CONFIRMED'),
    Survivor.STATUS_VERIFYING: (1.0, 0.6, 0.0, 'VERIFYING'),
    Survivor.STATUS_DELIVERING: (1.0, 0.85, 0.0, 'DELIVERING'),
    Survivor.STATUS_DELIVERED: (0.1, 0.9, 0.2, 'DELIVERED'),
    Survivor.STATUS_REJECTED: (0.5, 0.5, 0.5, 'REJECTED'),
    Survivor.STATUS_NO_PAYLOAD: (0.8, 0.2, 0.8, 'NO PAYLOAD'),
}


def rgba(r, g, b, a=1.0):
    return ColorRGBA(r=float(r), g=float(g), b=float(b), a=float(a))


class Visualizer(Node):
    def __init__(self):
        super().__init__('mission_visualizer')
        p = self.declare_parameter
        p('home_enu', [0.0, 0.0, 0.28])
        p('search_area', [15.0, 75.0, -30.0, 30.0])
        p('camera_width', 960)
        p('camera_height', 720)
        p('camera_hfov', 1.3)
        p('camera_lever_arm_frd', [0.25, 0.0, 0.03])
        p('odometry_topic', '')  # '' = auto-detect
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.home = tuple(float(v) for v in g('home_enu'))
        self.area = tuple(float(v) for v in g('search_area'))
        self.cam = DownCamera(int(g('camera_width')), int(g('camera_height')), float(g('camera_hfov')),
                              tuple(float(v) for v in g('camera_lever_arm_frd')))

        self.tf = TransformBroadcaster(self)
        self.static_tf = StaticTransformBroadcaster(self)
        self._static_camera_tf()
        self.pose = None
        self.flown = Path()
        self.flown.header.frame_id = 'map'
        self.survivors = []
        self.detections = []
        self.packages = []
        self.landings = []
        self.status = None

        self._px4_sub = Px4Subscriber(self, VehicleOdometry, 'vehicle_odometry', self._on_odom, PX4_QOS_SUB,
                                      explicit=str(g('odometry_topic')))
        self.create_subscription(SurvivorArray, '/uav/survivors', self._on_survivors, LATCHED)
        self.create_subscription(PoseArray, '/uav/detections/world', self._on_dets, 10)
        self.create_subscription(PoseArray, '/uav/payload/packages', lambda m: setattr(self, 'packages', m.poses), 10)
        self.create_subscription(PackageLanding, '/uav/payload/landed', lambda m: self.landings.append(m), RELIABLE)
        self.create_subscription(MissionStatus, '/uav/mission/status', self._on_status, 10)
        self.pub_path = self.create_publisher(Path, '/uav/path/flown', 10)
        self.pub_markers = self.create_publisher(MarkerArray, '/uav/markers', 10)
        self.create_timer(0.2, self._publish)
        self.create_timer(1.0, self._publish_path)  # up to ~2000 poses: too heavy for the marker rate

    def _static_camera_tf(self):
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = 'base_link'
        t.child_frame_id = 'camera_link'
        t.transform.translation.x = float(self.cam.lever[0])
        t.transform.translation.z = float(-self.cam.lever[2])
        s = math.sqrt(0.5)  # pitch +90 deg: camera +X looks down
        t.transform.rotation.y, t.transform.rotation.w = s, s
        self.static_tf.sendTransform(t)

    def _on_odom(self, msg):
        if not finite(msg.position[0], msg.q[0]):
            return
        pos = (float(msg.position[0]), float(msg.position[1]), float(msg.position[2]))
        q = tuple(float(v) for v in msg.q)
        self.pose = (pos, q)
        x, y, z = ned_to_enu(pos, self.home)
        qe = q_ned_frd_to_enu_flu(q)
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = 'map'
        t.child_frame_id = 'base_link'
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = float(x), float(y), float(z)
        (t.transform.rotation.w, t.transform.rotation.x,
         t.transform.rotation.y, t.transform.rotation.z) = (float(v) for v in qe)
        self.tf.sendTransform(t)
        last = self.flown.poses[-1].pose.position if self.flown.poses else None
        if last is None or math.dist((last.x, last.y, last.z), (x, y, z)) > 0.5:
            ps = PoseStamped()
            ps.header = t.header
            ps.pose.position = Point(x=x, y=y, z=z)
            ps.pose.orientation = t.transform.rotation
            self.flown.poses.append(ps)

    def _on_status(self, msg):
        if self.status is not None and self.status.state == 'RELOAD' and msg.state != 'RELOAD':
            self.flown.poses.clear()      # next mission of a loop: start with a clean map
            self.landings.clear()
            self.survivors, self.detections = [], []
            self.pub_markers.publish(MarkerArray(markers=[Marker(action=Marker.DELETEALL)]))
        self.status = msg

    def _on_survivors(self, msg):
        self.survivors = msg.survivors

    def _on_dets(self, msg):
        self.detections = [(p.position.x, p.position.y) for p in msg.poses]

    # --------------------------------------------------------------- markers
    def _m(self, ns, mid, mtype, color, scale=(1.0, 1.0, 1.0), lifetime=0.0):
        m = Marker()
        m.header.frame_id = 'map'
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns, m.id, m.type, m.action = ns, mid, mtype, Marker.ADD
        m.pose.orientation.w = 1.0
        m.scale.x, m.scale.y, m.scale.z = (float(v) for v in scale)
        m.color = color
        if lifetime:
            m.lifetime = Duration(seconds=lifetime).to_msg()
        return m

    def _publish_path(self):
        self.flown.header.stamp = self.get_clock().now().to_msg()
        self.pub_path.publish(self.flown)

    def _publish(self):
        arr = MarkerArray()
        x0, x1, y0, y1 = self.area
        area = self._m('search_area', 0, Marker.LINE_STRIP, rgba(1.0, 0.85, 0.2), (0.6, 0, 0))
        area.points = [Point(x=x, y=y, z=0.3) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0))]
        arr.markers.append(area)
        label = self._m('search_area', 1, Marker.TEXT_VIEW_FACING, rgba(1.0, 0.85, 0.2), (0, 0, 4.0))
        label.pose.position = Point(x=(x0 + x1) / 2, y=y1 + 5, z=1.0)
        label.text = 'SEARCH AREA'
        arr.markers.append(label)
        home = self._m('home', 0, Marker.CYLINDER, rgba(0.9, 0.9, 0.9, 0.8), (6.0, 6.0, 0.1))
        home.pose.position = Point(x=self.home[0], y=self.home[1], z=0.05)
        arr.markers.append(home)

        if self.pose is not None:
            pos, q = self.pose
            body = self._m('uav', 0, Marker.SPHERE, rgba(0.2, 0.6, 1.0), (0.9, 0.9, 0.3))
            x, y, z = ned_to_enu(pos, self.home)
            body.pose.position = Point(x=x, y=y, z=z)
            arr.markers.append(body)
            fp = self.cam.footprint(pos, q, self.home[2])
            if fp:
                foot = self._m('camera_footprint', 0, Marker.LINE_STRIP, rgba(0.2, 0.9, 1.0), (0.25, 0, 0))
                pts = [ned_to_enu(p, self.home) for p in fp]
                foot.points = [Point(x=a[0], y=a[1], z=0.2) for a in pts + pts[:1]]
                arr.markers.append(foot)
                rays = self._m('camera_footprint', 1, Marker.LINE_LIST, rgba(0.2, 0.9, 1.0, 0.35), (0.05, 0, 0))
                for a in pts:
                    rays.points += [Point(x=x, y=y, z=z), Point(x=a[0], y=a[1], z=0.2)]
                arr.markers.append(rays)

        dets = self._m('detections', 0, Marker.SPHERE_LIST, rgba(1.0, 0.4, 0.0, 0.9), (0.6, 0.6, 0.6), lifetime=1.0)
        dets.points = [Point(x=x, y=y, z=0.5) for x, y in self.detections]
        arr.markers.append(dets)

        for s in self.survivors:
            r, g, b, name = STATUS_STYLE.get(s.status, (1, 1, 1, '?'))
            body = self._m('survivors', s.id, Marker.CYLINDER, rgba(r, g, b, 0.85), (1.2, 1.2, 2.0))
            body.pose.position = Point(x=s.position.x, y=s.position.y, z=1.0)
            arr.markers.append(body)
            ring = self._m('survivor_rings', s.id, Marker.CYLINDER, rgba(r, g, b, 0.25), (8.0, 8.0, 0.05))
            ring.pose.position = Point(x=s.position.x, y=s.position.y, z=0.1)
            arr.markers.append(ring)
            txt = self._m('survivor_labels', s.id, Marker.TEXT_VIEW_FACING, rgba(1, 1, 1), (0, 0, 1.6))
            txt.pose.position = Point(x=s.position.x, y=s.position.y, z=4.5)
            txt.text = 'S%d %s\n%.6f, %.6f\n%d hits  conf %.2f' % (s.id, name, s.latitude, s.longitude,
                                                                   s.detection_count, s.confidence)
            if s.delivery_error >= 0:
                txt.text += '\ndrop error %.2f m' % s.delivery_error
            arr.markers.append(txt)

        for i, p in enumerate(self.packages):
            box = self._m('packages', i, Marker.CUBE, rgba(1.0, 1.0, 1.0), (0.45, 0.4, 0.35))
            box.pose = p
            arr.markers.append(box)
            cross = self._m('packages', 100 + i, Marker.CUBE, rgba(0.85, 0.1, 0.1), (0.46, 0.12, 0.36))
            cross.pose = p
            arr.markers.append(cross)
        for i, l in enumerate(self.landings):
            line = self._m('drop_lines', i, Marker.LINE_LIST, rgba(0.1, 1.0, 0.3), (0.12, 0, 0))
            line.points = [Point(x=l.release_position.x, y=l.release_position.y, z=l.release_position.z),
                           Point(x=l.landed_position.x, y=l.landed_position.y, z=l.landed_position.z)]
            arr.markers.append(line)

        if self.status is not None and self.pose is not None:
            st = self.status
            hud = self._m('hud', 0, Marker.TEXT_VIEW_FACING, rgba(0.6, 1.0, 0.6), (0, 0, 2.0))
            x, y, z = ned_to_enu(self.pose[0], self.home)
            hud.pose.position = Point(x=x, y=y, z=z + 4.0)
            hud.text = '%s  %.0f%%\n%s\nsurvivors %d | delivered %d' % (
                st.state, 100 * st.survey_progress, st.detail, st.survivors_found, st.packages_delivered)
            arr.markers.append(hud)
        self.pub_markers.publish(arr)


def main(args=None):
    rclpy.init(args=args)
    node = Visualizer()
    try:
        spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
