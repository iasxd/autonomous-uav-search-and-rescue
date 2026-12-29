#!/usr/bin/env python3
"""Servo-actuated payload release for the disaster-relief UAV.

Release sequence for bay k (1-based):
  1. command the release-rod servo to k * servo_step   (/uav/payload/servo_cmd -> Gazebo JointPositionController)
  2. after servo_travel_time, detach the package       (/uav/payload/bay_k/detach -> Gazebo DetachableJoint)
  3. track the falling package via its Gazebo odometry and publish where it lands.

Interfaces
  service  /uav/payload/release      disaster_relief_interfaces/ReleasePackage  (bay 0 = next)
  service  /uav/payload/release_next std_srvs/Trigger  (CLI convenience)
  service  /uav/payload/reload       std_srvs/Trigger  (UAV landed: put dropped packages back in their bays)
  topic    /uav/payload/status       disaster_relief_interfaces/PayloadStatus
  topic    /uav/payload/landed       disaster_relief_interfaces/PackageLanding
  topic    /uav/payload/packages     geometry_msgs/PoseArray (map) live package poses
"""
import math

import rclpy
from disaster_relief_interfaces.msg import PackageLanding, PayloadStatus
from disaster_relief_interfaces.srv import ReleasePackage
from geometry_msgs.msg import Point, PoseArray
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import Empty, Float64, String
from std_srvs.srv import Trigger

from .common import RELIABLE, spin
from .gz_reload import GzReloader


class Bay:
    def __init__(self, idx):
        self.idx = idx
        self.attached = True          # as last reported by Gazebo
        self.released = False         # release commanded
        self.release_time = None
        self.release_pos = None
        self.pose = None
        self.speed = 0.0
        self.peak_speed = 0.0
        self.still_since = None
        self.landed = False


class PayloadController(Node):
    def __init__(self):
        super().__init__('payload_controller')
        self.declare_parameter('bays', 3)
        self.declare_parameter('package_models', ['medkit_1', 'medkit_2', 'medkit_3'])
        self.declare_parameter('servo_step', math.radians(60.0))
        self.declare_parameter('servo_travel_time', 0.6)
        self.declare_parameter('landed_speed', 0.05)
        self.declare_parameter('landed_height', 0.3)
        self.declare_parameter('landed_still_time', 0.5)
        self.declare_parameter('world', 'disaster_zone')
        self.declare_parameter('uav_model', 'x500_relief_0')
        self.declare_parameter('bay_offsets_x', [-0.105, 0.0, 0.105])  # in the UAV model frame
        self.declare_parameter('bay_height', 0.175)
        n = int(self.get_parameter('bays').value)
        models = list(self.get_parameter('package_models').value)
        self.step = float(self.get_parameter('servo_step').value)
        self.travel = float(self.get_parameter('servo_travel_time').value)
        self.land_v = float(self.get_parameter('landed_speed').value)
        self.land_h = float(self.get_parameter('landed_height').value)
        self.land_t = float(self.get_parameter('landed_still_time').value)

        self.models = models
        self.bay_x = [float(v) for v in self.get_parameter('bay_offsets_x').value]
        self.bay_z = float(self.get_parameter('bay_height').value)
        self.reloader = None  # created on first use: only looping missions need gz-transport

        self.bays = [Bay(i + 1) for i in range(n)]
        self.servo_angle = 0.0
        self.last_event = 'ready: %d packages loaded' % n
        self.pending = []  # (due_time, bay)

        self.pub_servo = self.create_publisher(Float64, '/uav/payload/servo_cmd', RELIABLE)
        self.pub_detach = [self.create_publisher(Empty, '/uav/payload/bay_%d/detach' % b.idx, RELIABLE)
                           for b in self.bays]
        for b, model in zip(self.bays, models):
            self.create_subscription(String, '/uav/payload/bay_%d/state' % b.idx,
                                     lambda m, b=b: self._on_bay_state(b, m), RELIABLE)
            self.create_subscription(Odometry, '/model/%s/odometry' % model,
                                     lambda m, b=b: self._on_odom(b, m), RELIABLE)
        self.pub_status = self.create_publisher(PayloadStatus, '/uav/payload/status', 10)
        self.pub_landed = self.create_publisher(PackageLanding, '/uav/payload/landed', RELIABLE)
        self.pub_poses = self.create_publisher(PoseArray, '/uav/payload/packages', 10)
        self.create_service(ReleasePackage, '/uav/payload/release', self._srv_release)
        self.create_service(Trigger, '/uav/payload/release_next', self._srv_trigger)
        self.create_service(Trigger, '/uav/payload/reload', self._srv_reload)
        self.create_timer(0.05, self._tick)
        self.create_timer(0.5, self._publish_status)
        self.get_logger().info('Payload controller ready: %d bays (%s)' % (n, ', '.join(models)))

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def remaining(self):
        return sum(1 for b in self.bays if not b.released)

    # --------------------------------------------------------------- release
    def _release(self, bay_idx):
        if bay_idx == 0:
            free = [b for b in self.bays if not b.released]
            if not free:
                return False, 0, 'no packages left'
            bay = free[0]
        else:
            if not 1 <= bay_idx <= len(self.bays):
                return False, bay_idx, 'invalid bay %d' % bay_idx
            bay = self.bays[bay_idx - 1]
            if bay.released:
                return False, bay_idx, 'bay %d already released' % bay_idx
        bay.released = True
        self.servo_angle = self.step * bay.idx
        self.pub_servo.publish(Float64(data=self.servo_angle))
        self.pending.append((self._now() + self.travel, bay))
        self.last_event = 'servo -> %.0f deg, releasing bay %d' % (math.degrees(self.servo_angle), bay.idx)
        self.get_logger().info(self.last_event)
        return True, bay.idx, self.last_event

    def _srv_release(self, req, res):
        res.success, res.bay, res.message = self._release(int(req.bay))
        res.packages_remaining = self.remaining()
        return res

    def _srv_trigger(self, req, res):
        ok, bay, msg = self._release(0)
        res.success, res.message = ok, msg
        return res

    # ---------------------------------------------------------------- reload
    def _srv_reload(self, req, res):
        if self.pending:
            res.success, res.message = False, 'release in progress'
            return res
        try:
            if self.reloader is None:
                self.reloader = GzReloader(str(self.get_parameter('world').value),
                                           str(self.get_parameter('uav_model').value))
            for i, bay in enumerate(self.bays):
                if bay.released:
                    self.reloader.reload(self.models[i], bay.idx, (self.bay_x[i], 0.0, self.bay_z))
                    self.bays[i].__init__(bay.idx)  # in place: the subscriptions hold this object
        except (ImportError, RuntimeError) as e:
            res.success, res.message = False, 'reload failed: %s' % e
            self.get_logger().error(res.message)
            return res
        self.servo_angle = 0.0
        self.pub_servo.publish(Float64(data=0.0))
        self.last_event = 'reloaded: %d packages on board' % self.remaining()
        self.get_logger().info(self.last_event)
        res.success, res.message = True, self.last_event
        return res

    # ---------------------------------------------------------------- inputs
    def _on_bay_state(self, bay, msg):
        attached = 'detach' not in msg.data.lower()
        if bay.attached and not attached:
            self.get_logger().info('Gazebo: bay %d joint detached' % bay.idx)
        bay.attached = attached

    def _on_odom(self, bay, msg):
        v = msg.twist.twist.linear
        bay.pose = msg.pose.pose
        bay.speed = math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z)

    # ------------------------------------------------------------------ loop
    def _tick(self):
        now = self._now()
        for due, bay in list(self.pending):
            if now >= due:
                self.pending.remove((due, bay))
                self.pub_detach[bay.idx - 1].publish(Empty())
                bay.release_time = now
                if bay.pose is not None:
                    p = bay.pose.position
                    bay.release_pos = (p.x, p.y, p.z)
                self.last_event = 'bay %d released' % bay.idx
                self.get_logger().info('Package in bay %d released (detach sent)' % bay.idx)
        for bay in self.bays:
            if not bay.released or bay.landed or bay.release_time is None or bay.pose is None:
                continue
            if now - bay.release_time < 0.3:
                continue
            bay.peak_speed = max(bay.peak_speed, bay.speed)
            if bay.speed < self.land_v and bay.pose.position.z < self.land_h:
                bay.still_since = bay.still_since or now
                if now - bay.still_since >= self.land_t:
                    self._landed(bay, now)
            else:
                bay.still_since = None
        poses = PoseArray()
        poses.header.stamp = self.get_clock().now().to_msg()
        poses.header.frame_id = 'map'
        poses.poses = [b.pose for b in self.bays if b.pose is not None]
        self.pub_poses.publish(poses)

    def _landed(self, bay, now):
        bay.landed = True
        p = bay.pose.position
        m = PackageLanding()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = 'map'
        m.bay = bay.idx
        if bay.release_pos:
            m.release_position = Point(x=bay.release_pos[0], y=bay.release_pos[1], z=bay.release_pos[2])
        m.landed_position = Point(x=p.x, y=p.y, z=p.z)
        m.fall_time = float(now - bay.release_time - self.land_t)
        m.impact_speed = float(bay.peak_speed)
        self.pub_landed.publish(m)
        self.last_event = 'bay %d package landed at (%.2f, %.2f)' % (bay.idx, p.x, p.y)
        self.get_logger().info(self.last_event + ', peak speed %.1f m/s' % bay.peak_speed)

    def _publish_status(self):
        s = PayloadStatus()
        s.header.stamp = self.get_clock().now().to_msg()
        s.packages_total = len(self.bays)
        s.packages_remaining = self.remaining()
        free = [b.idx for b in self.bays if not b.released]
        s.next_bay = free[0] if free else 0
        s.servo_angle = self.servo_angle
        s.bay_attached = [b.attached for b in self.bays]
        s.last_event = self.last_event
        self.pub_status.publish(s)


def main(args=None):
    rclpy.init(args=args)
    node = PayloadController()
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
