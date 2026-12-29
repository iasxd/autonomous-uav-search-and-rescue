#!/usr/bin/env python3
"""Autonomous search-and-deliver mission for the disaster-relief UAV (PX4 offboard).

Flow
  WAIT_FOR_PX4 -> ARMING -> TAKEOFF -> SURVEY (lawnmower over the search area)
     on a confirmed survivor:  VERIFY (hover overhead, re-detect, refine geotag)
                               [AWAIT_OPERATOR if auto_confirm is false]
                               DESCEND -> HOLD_DROP -> RELEASE -> POST_DROP -> CLIMB -> RESUME -> SURVEY
  survey finished -> deliver any remaining confirmed survivors -> RETURN -> LAND -> DONE
  with loop:=true, after landing: RELOAD (packages back on board) -> ARMING -> ... next mission

Control: PX4 offboard position control. Setpoints are produced by an
acceleration- and speed-limited "carrot" so the vehicle flies smooth,
low-tilt paths (keeps the camera footprint stable for detection).

Survivor geotagging: detections from /uav/detections (already projected to the
ground plane by human_detector) are clustered; a cluster with enough hits
becomes a confirmed survivor with world ENU and WGS84 coordinates.
"""
import csv
import json
import math
import os
from datetime import datetime

import rclpy
from builtin_interfaces.msg import Time as TimeMsg
from disaster_relief_interfaces.msg import MissionStatus, PackageLanding, Survivor, SurvivorArray
from disaster_relief_interfaces.srv import ReleasePackage
from geometry_msgs.msg import Point, PointStamped, PoseStamped
from nav_msgs.msg import Path
from px4_msgs.msg import (OffboardControlMode, TrajectorySetpoint, VehicleCommand, VehicleLocalPosition,
                          VehicleStatus)
from rclpy.node import Node
from std_srvs.srv import Trigger
from vision_msgs.msg import Detection2DArray

from .common import LATCHED, PX4_QOS_PUB, PX4_QOS_SUB, RELIABLE, Px4Subscriber, finite, spin
from .coverage import lawnmower, path_length
from .geometry import DownCamera, enu_to_ned, ned_to_enu, ned_to_geo, quat_from_yaw

TICK = 0.05  # 20 Hz control loop
STATUS_NAMES = {0: 'CANDIDATE', 1: 'CONFIRMED', 2: 'VERIFYING', 3: 'DELIVERING', 4: 'DELIVERED', 5: 'REJECTED',
                6: 'NO_PAYLOAD'}


class Cluster:
    """A survivor hypothesis built from geolocated detections."""

    def __init__(self, cid, x, y, score, stamp):
        self.id = cid
        self.sx, self.sy, self.n = x, y, 1
        self.conf_sum = score
        self.first_seen = self.last_seen = stamp
        self.status = Survivor.STATUS_CANDIDATE
        self.verify_pts = []
        self.lat = self.lon = float('nan')
        self.landed = None
        self.drop = None              # planned release point (ENU), offset from the survivor
        self.delivery_error = -1.0
        self.bay = 0

    @property
    def x(self):
        return self.sx / self.n

    @property
    def y(self):
        return self.sy / self.n

    @property
    def conf(self):
        return self.conf_sum / self.n

    def add(self, x, y, score, stamp):
        self.sx += x
        self.sy += y
        self.n += 1
        self.conf_sum += score
        self.last_seen = stamp

    def reset_position(self, x, y):
        k = self.n
        self.sx, self.sy = x * k, y * k


class MissionManager(Node):
    def __init__(self):
        super().__init__('mission_manager')
        p = self.declare_parameter
        p('search_area', [15.0, 75.0, -30.0, 30.0])  # x_min, x_max, y_min, y_max (world ENU)
        p('home_enu', [0.0, 0.0, 0.28])
        p('scan_altitude', 15.0)
        p('lane_overlap', 0.3)
        p('scan_yaw_deg', 0.0)                         # NED yaw (0 = north)
        p('scan_speed', 3.5)
        p('cruise_speed', 5.0)
        p('vertical_speed', 1.5)
        p('max_accel', 1.5)
        p('waypoint_tolerance', 1.0)
        p('camera_width', 960)
        p('camera_height', 720)
        p('camera_hfov', 1.3)
        p('min_confidence', 0.3)
        p('cluster_radius', 4.0)
        p('min_detections', 3)
        p('min_cluster_confidence', 0.5)  # mean YOLO score a cluster needs to be confirmed
        p('package_exclusion_radius', 2.5)  # ignore detections this close to a landed package
        p('verify_time', 4.0)
        p('verify_min_detections', 2)
        p('auto_confirm', True)
        p('operator_timeout', 90.0)
        p('deliver_during_survey', True)
        p('drop_altitude', 8.0)
        p('drop_offset', 1.5)             # release this far from the survivor (towards base), not on them
        p('drop_position_tolerance', 0.4)
        p('drop_velocity_tolerance', 0.25)
        p('drop_settle_time', 2.0)
        p('drop_max_wait', 25.0)
        p('post_drop_wait', 3.0)
        p('packages', 3)
        p('startup_settle_time', 20.0)    # wait after PX4 appears (EKF convergence, param setup)
        p('loop', False)                  # after landing: reload the packages and fly the mission again
        p('loop_pause', 8.0)              # time on the pad between missions [s]
        p('report_dir', '~/.ros/disaster_relief')
        p('ground_truth_file', '')
        p('px4_ns', '/fmu')
        p('local_position_topic', '')   # '' = auto-detect (/fmu/out/vehicle_local_position[_vN])
        p('vehicle_status_topic', '')   # '' = auto-detect (/fmu/out/vehicle_status[_vN])
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.P = {n: g(n) for n in (
            'scan_altitude', 'lane_overlap', 'scan_speed', 'cruise_speed', 'vertical_speed', 'max_accel',
            'waypoint_tolerance', 'min_confidence', 'cluster_radius', 'min_detections', 'min_cluster_confidence',
            'package_exclusion_radius', 'drop_offset', 'verify_time',
            'verify_min_detections', 'auto_confirm', 'operator_timeout', 'deliver_during_survey', 'drop_altitude',
            'drop_position_tolerance', 'drop_velocity_tolerance', 'drop_settle_time', 'drop_max_wait',
            'post_drop_wait', 'startup_settle_time', 'loop', 'loop_pause')}
        self.home = tuple(float(v) for v in g('home_enu'))
        self.area = tuple(float(v) for v in g('search_area'))
        self.yaw = math.radians(float(g('scan_yaw_deg')))
        self.packages = int(g('packages'))
        self.report_dir = os.path.expanduser(str(g('report_dir')))
        self.gt = self._load_ground_truth(str(g('ground_truth_file')))
        ns = str(g('px4_ns'))

        # ---- survey plan
        cam = DownCamera(int(g('camera_width')), int(g('camera_height')), float(g('camera_hfov')))
        swath, along = cam.ground_size(self.P['scan_altitude'])
        if abs(math.sin(self.yaw)) > 0.7:  # flying east/west: the wide image axis points north
            self.get_logger().warn('scan_yaw is east/west: lanes still run north-south; '
                                   'swath uses the narrow image axis')
            swath = along
        wps, spacing = lawnmower(*self.area, swath=swath, overlap=self.P['lane_overlap'],
                                 start_near=(self.home[0], self.home[1]))
        self.survey = [enu_to_ned((x, y, 0.0), self.home)[:2] for x, y in wps]
        self.survey_len = path_length([(0.0, 0.0)] + self.survey)
        self.get_logger().info('Survey: %d lanes, spacing %.1f m (swath %.1f m @ %.0f m AGL), %d waypoints, %.0f m'
                               % (len(wps) // 2, spacing, swath, self.P['scan_altitude'], len(wps), self.survey_len))

        # ---- PX4 I/O
        self.pub_ocm = self.create_publisher(OffboardControlMode, ns + '/in/offboard_control_mode', PX4_QOS_PUB)
        self.pub_sp = self.create_publisher(TrajectorySetpoint, ns + '/in/trajectory_setpoint', PX4_QOS_PUB)
        self.pub_cmd = self.create_publisher(VehicleCommand, ns + '/in/vehicle_command', PX4_QOS_PUB)
        # PX4 >= 1.16 appends _v<N> to versioned topics; resolved at runtime (override with *_topic params)
        self._px4_subs = [
            Px4Subscriber(self, VehicleLocalPosition, 'vehicle_local_position', self._on_local, PX4_QOS_SUB, ns,
                          str(g('local_position_topic'))),
            Px4Subscriber(self, VehicleStatus, 'vehicle_status', self._on_status, PX4_QOS_SUB, ns,
                          str(g('vehicle_status_topic')))]
        # ---- mission I/O
        self.create_subscription(Detection2DArray, '/uav/detections', self._on_detections, RELIABLE)
        self.create_subscription(PackageLanding, '/uav/payload/landed', self._on_landed, RELIABLE)
        self.release_cli = self.create_client(ReleasePackage, '/uav/payload/release')
        self.reload_cli = self.create_client(Trigger, '/uav/payload/reload')
        self.create_service(Trigger, '/uav/mission/confirm_delivery', self._srv_confirm)
        self.create_service(Trigger, '/uav/mission/reject_delivery', self._srv_reject)
        self.create_service(Trigger, '/uav/mission/abort', self._srv_abort)
        self.pub_status = self.create_publisher(MissionStatus, '/uav/mission/status', 10)
        self.pub_surv = self.create_publisher(SurvivorArray, '/uav/survivors', LATCHED)
        self.pub_plan = self.create_publisher(Path, '/uav/path/planned', LATCHED)
        self.pub_target = self.create_publisher(PointStamped, '/uav/mission/target', 10)

        # ---- state
        self.lp = None
        self.status = None
        self.ref = None
        self.state = 'WAIT_FOR_PX4'
        self.state_t = self._now()
        self.detail = ''
        self.px4_seen_t = None
        self.last_pos = None
        self.run = 0
        self.aborted = False
        self._reset_mission()

        self._publish_plan()
        self.create_timer(TICK, self._tick)
        self.create_timer(0.5, self._publish_status)

    def _reset_mission(self):
        """Everything that belongs to a single mission (called again for each loop)."""
        self.run += 1
        self.packages_left = self.packages
        self.sp = None                 # carrot position (NED)
        self.sp_v = [0.0, 0.0, 0.0]    # carrot velocity (NED)
        self.goal = None
        self.wp_idx = 0
        self.resume_point = None
        self.clusters = []
        self.next_id = 1
        self.target = None
        self.queue = []
        self.offboard_ticks = 0
        self.settle_since = None
        self.release_future = None
        self.delivered = 0
        self.reload_future = None
        self.reload_tries = 0
        self.flown = 0.0
        self.report_written = False
        self.mission_start = None
        self.verify_started = False
        self.verify_t0 = 0.0
        self.operator_decision = None
        self.release_pos = (0.0, 0.0, 0.0)

    # ================================================================ helpers
    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _stamp(self):
        return self.get_clock().now().to_msg()

    def _px4_time(self):
        return int(self.get_clock().now().nanoseconds / 1000)

    def _set_state(self, s, detail=''):
        if s != self.state:
            self.get_logger().info('[%s] -> [%s] %s' % (self.state, s, detail))
        self.state, self.detail, self.state_t = s, detail, self._now()

    def _elapsed(self):
        return self._now() - self.state_t

    def _z(self, alt_agl):
        """NED z of an altitude above ground (ground is home_z below the origin)."""
        return self.home[2] - alt_agl

    def _pos(self):
        return (self.lp.x, self.lp.y, self.lp.z)

    def _vel(self):
        return (self.lp.vx, self.lp.vy, self.lp.vz)

    def _cmd(self, command, p1=0.0, p2=0.0, p7=0.0):
        m = VehicleCommand()
        m.timestamp = self._px4_time()
        m.command = command
        m.param1, m.param2, m.param7 = float(p1), float(p2), float(p7)
        m.target_system = m.target_component = 1
        m.source_system = m.source_component = 1
        m.from_external = True
        self.pub_cmd.publish(m)

    def _load_ground_truth(self, path):
        if not path or not os.path.exists(path):
            return []
        out = []
        for line in open(path):  # tiny parser for the generated flow-style YAML list
            line = line.strip()
            if line.startswith('- {') and 'x:' in line:
                body = line[3:-1]
                d = {}
                for kv in body.split(', '):
                    k, v = kv.split(': ', 1)
                    d[k.strip()] = v.strip().strip('"')
                out.append({'id': int(d['id']), 'x': float(d['x']), 'y': float(d['y']), 'model': d.get('model', '')})
        return out

    # ================================================================ inputs
    def _on_local(self, msg):
        self.lp = msg
        if msg.xy_global and finite(msg.ref_lat, msg.ref_lon):
            self.ref = (msg.ref_lat, msg.ref_lon)
        pos = (msg.x, msg.y)
        if self.last_pos is not None and self.state in ('SURVEY',):
            self.flown += math.hypot(pos[0] - self.last_pos[0], pos[1] - self.last_pos[1])
        self.last_pos = pos

    def _on_status(self, msg):
        self.status = msg

    def _on_detections(self, msg):
        if self.state in ('WAIT_FOR_PX4', 'ARMING', 'TAKEOFF', 'LAND', 'RELOAD', 'DONE'):
            return
        allow_new = self.state in ('SURVEY', 'RESUME', 'VERIFY', 'CLIMB')
        stamp = msg.header.stamp
        for d in msg.detections:
            if not d.results:
                continue
            h = d.results[0]
            x, y = h.pose.pose.position.x, h.pose.pose.position.y
            if h.hypothesis.score < self.P['min_confidence'] or not finite(x, y):
                continue
            if any(c.landed and math.hypot(c.landed[0] - x, c.landed[1] - y) < self.P['package_exclusion_radius']
                   for c in self.clusters):
                continue                  # a dropped medkit seen from above, not a person
            best, bd = None, self.P['cluster_radius']
            for c in self.clusters:
                dd = math.hypot(c.x - x, c.y - y)
                if dd < bd:
                    best, bd = c, dd
            if best is None:
                if allow_new:
                    self.clusters.append(Cluster(self.next_id, x, y, h.hypothesis.score, stamp))
                    self.next_id += 1
                continue
            best.add(x, y, h.hypothesis.score, stamp)
            if self.state == 'VERIFY' and best is self.target and self.verify_started:
                best.verify_pts.append((x, y))
            if (best.status == Survivor.STATUS_CANDIDATE and best.n >= self.P['min_detections']
                    and best.conf >= self.P['min_cluster_confidence']):
                self._geotag(best)
                best.status = Survivor.STATUS_CONFIRMED
                self.get_logger().info('SURVIVOR %d CONFIRMED at world (%.1f, %.1f) lat %.7f lon %.7f '
                                       '(%d detections, conf %.2f)'
                                       % (best.id, best.x, best.y, best.lat, best.lon, best.n, best.conf))
                if self.packages_left > 0:
                    self.queue.append(best)
                else:
                    best.status = Survivor.STATUS_NO_PAYLOAD
                self._publish_survivors()

    def _geotag(self, c):
        if self.ref is not None:
            c.lat, c.lon = ned_to_geo(c.y - self.home[1], c.x - self.home[0], *self.ref)

    def _on_landed(self, msg):
        for c in self.clusters:
            if c.bay == msg.bay and c.status == Survivor.STATUS_DELIVERED:
                c.landed = (msg.landed_position.x, msg.landed_position.y)
                drop = c.drop or (c.x, c.y)
                c.delivery_error = math.hypot(c.landed[0] - drop[0], c.landed[1] - drop[1])
                self.get_logger().info('Package (bay %d) for survivor %d landed at (%.2f, %.2f): %.2f m from the '
                                       'drop point, %.2f m from the survivor, fall %.1f s'
                                       % (msg.bay, c.id, c.landed[0], c.landed[1], c.delivery_error,
                                          math.hypot(c.landed[0] - c.x, c.landed[1] - c.y), msg.fall_time))
                self._publish_survivors()

    def _srv_confirm(self, req, res):
        if self.state == 'AWAIT_OPERATOR' and self.target is not None:
            self.operator_decision = True
            res.success, res.message = True, 'delivery to survivor %d confirmed' % self.target.id
        else:
            res.success, res.message = False, 'no delivery awaiting confirmation (state %s)' % self.state
        return res

    def _srv_reject(self, req, res):
        if self.state == 'AWAIT_OPERATOR' and self.target is not None:
            self.operator_decision = False
            res.success, res.message = True, 'survivor %d rejected' % self.target.id
        else:
            res.success, res.message = False, 'no delivery awaiting confirmation (state %s)' % self.state
        return res

    def _srv_abort(self, req, res):
        self.aborted = True  # also ends the loop
        if self.state in ('LAND', 'RELOAD', 'DONE'):
            if self.state == 'RELOAD':
                self._set_state('DONE', 'loop stopped by the operator')
            res.success, res.message = True, 'already home: no further missions'
            return res
        self.get_logger().warn('Mission abort requested: returning home')
        self.queue.clear()
        self._go_home()
        res.success, res.message = True, 'returning home'
        return res

    # ============================================================ setpoints
    def _carrot(self, h_speed, v_speed):
        """Advance the setpoint towards self.goal with speed/acceleration limits."""
        a = self.P['max_accel']
        # horizontal
        dx, dy = self.goal[0] - self.sp[0], self.goal[1] - self.sp[1]
        dist = math.hypot(dx, dy)
        vmax = min(h_speed, math.sqrt(2 * a * 0.8 * dist)) if dist > 1e-3 else 0.0
        des = (dx / dist * vmax, dy / dist * vmax) if dist > 1e-3 else (0.0, 0.0)
        for i in (0, 1):
            dv = max(-a * TICK, min(a * TICK, des[i] - self.sp_v[i]))
            self.sp_v[i] += dv
        # vertical
        dz = self.goal[2] - self.sp[2]
        vz = math.copysign(min(v_speed, math.sqrt(2 * a * 0.8 * abs(dz))), dz) if abs(dz) > 1e-3 else 0.0
        self.sp_v[2] += max(-a * TICK, min(a * TICK, vz - self.sp_v[2]))
        for i in range(3):
            self.sp[i] += self.sp_v[i] * TICK
        if dist < 0.05 and math.hypot(self.sp_v[0], self.sp_v[1]) < 0.1:
            self.sp[0], self.sp[1] = self.goal[0], self.goal[1]
            self.sp_v[0] = self.sp_v[1] = 0.0
        if abs(dz) < 0.05 and abs(self.sp_v[2]) < 0.1:
            self.sp[2] = self.goal[2]
            self.sp_v[2] = 0.0

    def _arrived(self, tol=None):
        tol = self.P['waypoint_tolerance'] if tol is None else tol
        if self.sp is None or self.goal is None:
            return False
        sp_done = all(abs(self.sp[i] - self.goal[i]) < 1e-6 for i in range(3))
        p = self._pos()
        return sp_done and math.dist(p, self.goal) < tol

    def _publish_setpoint(self):
        ocm = OffboardControlMode()
        ocm.timestamp = self._px4_time()
        ocm.position = True
        ocm.velocity = True
        self.pub_ocm.publish(ocm)
        if self.sp is None:
            return
        sp = TrajectorySetpoint()
        sp.timestamp = ocm.timestamp
        sp.position = [float(v) for v in self.sp]
        sp.velocity = [float(v) for v in self.sp_v]
        sp.acceleration = [float('nan')] * 3
        sp.yaw = float(self.yaw)
        sp.yawspeed = float('nan')
        self.pub_sp.publish(sp)

    # ============================================================ main loop
    def _tick(self):
        if self.lp is None or self.status is None:
            self.detail = 'waiting for PX4 (is MicroXRCEAgent running?)'
            return
        handler = getattr(self, '_st_' + self.state.lower())
        handler()
        # WAIT_FOR_PX4 streams too: after a landing PX4 is still in offboard mode, and its preflight check then
        # fails without an offboard signal, so a looped mission would wait forever.
        if self.state not in ('LAND', 'RELOAD', 'DONE'):
            self._publish_setpoint()

    # -- states ---------------------------------------------------------------
    def _st_wait_for_px4(self):
        if self.px4_seen_t is None:
            self.px4_seen_t = self._now()
            self.get_logger().info('PX4 is up; letting the estimator settle for %.0f s'
                                   % self.P['startup_settle_time'])
        ok = self.lp.xy_valid and self.lp.z_valid and self.status.pre_flight_checks_pass
        settled = self._now() - self.px4_seen_t >= self.P['startup_settle_time']
        if ok and settled and self.ref is not None:
            self.sp = list(self._pos())
            self.sp_v = [0.0, 0.0, 0.0]
            self.goal = list(self.sp)
            self.offboard_ticks = 0
            self._set_state('ARMING', 'streaming setpoints before offboard switch')
        else:
            self.detail = 'waiting for EKF / preflight checks'

    def _st_arming(self):
        self.offboard_ticks += 1
        self.sp = [self.lp.x, self.lp.y, self.lp.z]
        self.goal = list(self.sp)
        if self.offboard_ticks == 20:  # 1 s of setpoints before requesting offboard
            self._cmd(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 6.0)
        if self.offboard_ticks >= 25 and self.offboard_ticks % 20 == 5:
            if self.status.nav_state != VehicleStatus.NAVIGATION_STATE_OFFBOARD:
                self._cmd(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 6.0)
            elif self.status.arming_state != VehicleStatus.ARMING_STATE_ARMED:
                self._cmd(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0)
        if (self.status.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD
                and self.status.arming_state == VehicleStatus.ARMING_STATE_ARMED):
            self.mission_start = self._now()
            self.goal = [self.lp.x, self.lp.y, self._z(self.P['scan_altitude'])]
            self._set_state('TAKEOFF', 'climbing to %.0f m' % self.P['scan_altitude'])
        elif self.offboard_ticks > 400:
            self.detail = 'still trying to enter offboard / arm (check PX4 console for preflight failures)'

    def _check_offboard(self):
        if self.status.nav_state != VehicleStatus.NAVIGATION_STATE_OFFBOARD:
            self.get_logger().error('PX4 left offboard mode (nav_state=%d): mission suspended, PX4 failsafe in charge'
                                    % self.status.nav_state)
            self._set_state('DONE', 'PX4 left offboard mode')
            self._write_report()
            return False
        return True

    def _st_takeoff(self):
        if not self._check_offboard():
            return
        self._carrot(0.0, self.P['vertical_speed'])
        if self._arrived():
            self.wp_idx = 0
            self._set_state('SURVEY', 'lawnmower survey started')
            self._goal_wp()

    def _goal_wp(self):
        n, e = self.survey[self.wp_idx]
        self.goal = [n, e, self._z(self.P['scan_altitude'])]

    def _st_survey(self):
        if not self._check_offboard():
            return
        speed = self.P['cruise_speed'] if self.wp_idx == 0 else self.P['scan_speed']
        self._carrot(speed, self.P['vertical_speed'])
        self.detail = 'waypoint %d/%d' % (self.wp_idx + 1, len(self.survey))
        if self.queue and self.P['deliver_during_survey']:
            self.resume_point = list(self.sp)
            self._start_delivery(self._pop_nearest())
            return
        if self._arrived(1.5):
            self.wp_idx += 1
            if self.wp_idx >= len(self.survey):
                self.get_logger().info('Survey complete: %d survivors confirmed'
                                       % sum(c.status >= Survivor.STATUS_CONFIRMED and
                                             c.status != Survivor.STATUS_REJECTED for c in self.clusters))
                self.resume_point = None
                self._next_after_survey()
            else:
                self._goal_wp()

    def _pop_nearest(self):
        """Remove and return the queued survivor closest to the vehicle (greedy delivery order)."""
        p = self._pos()

        def dist(c):
            n, e, _ = enu_to_ned((c.x, c.y, 0.0), self.home)
            return math.hypot(n - p[0], e - p[1])
        c = min(self.queue, key=dist)
        self.queue.remove(c)
        return c

    def _next_after_survey(self):
        self.queue = [c for c in self.queue if c.status == Survivor.STATUS_CONFIRMED]
        if self.queue and self.packages_left > 0:
            self._start_delivery(self._pop_nearest())
        else:
            self._go_home()

    def _start_delivery(self, c):
        if self.packages_left <= 0:
            c.status = Survivor.STATUS_NO_PAYLOAD
            self._resume_or_finish()
            return
        self.target = c
        c.status = Survivor.STATUS_VERIFYING
        c.verify_pts = []
        self.verify_started = False
        n, e, _ = enu_to_ned((c.x, c.y, 0.0), self.home)
        self.goal = [n, e, self._z(self.P['scan_altitude'])]
        self._set_state('VERIFY', 'flying over survivor %d to verify' % c.id)
        self._publish_survivors()

    def _st_verify(self):
        if not self._check_offboard():
            return
        c = self.target
        self._carrot(self.P['cruise_speed'], self.P['vertical_speed'])
        if not self.verify_started:
            if self._arrived(1.0):
                self.verify_started = True
                self.verify_t0 = self._now()
                c.verify_pts = []
            return
        if self._now() - self.verify_t0 < self.P['verify_time']:
            self.detail = 'verifying survivor %d (%d re-detections)' % (c.id, len(c.verify_pts))
            return
        if len(c.verify_pts) >= self.P['verify_min_detections']:
            # nadir detections are the most accurate: use their mean as the drop point
            x = sum(q[0] for q in c.verify_pts) / len(c.verify_pts)
            y = sum(q[1] for q in c.verify_pts) / len(c.verify_pts)
            c.reset_position(x, y)
            self._geotag(c)
            self.get_logger().info('Survivor %d verified (%d detections overhead): drop point world (%.2f, %.2f) '
                                   'lat %.7f lon %.7f' % (c.id, len(c.verify_pts), c.x, c.y, c.lat, c.lon))
            if self.P['auto_confirm']:
                self._begin_descent()
            else:
                self.operator_decision = None
                self.get_logger().warn('Awaiting operator: ros2 service call /uav/mission/confirm_delivery '
                                       'std_srvs/srv/Trigger  (or reject_delivery)')
                self._set_state('AWAIT_OPERATOR', 'survivor %d: confirm delivery?' % c.id)
        else:
            c.status = Survivor.STATUS_REJECTED
            self.get_logger().warn('Survivor %d NOT re-detected overhead (%d hits): rejected as false positive'
                                   % (c.id, len(c.verify_pts)))
            self.target = None
            self._publish_survivors()
            self._resume_or_finish()

    def _st_await_operator(self):
        if not self._check_offboard():
            return
        self._carrot(0.0, self.P['vertical_speed'])
        dec = self.operator_decision
        if dec is True:
            self._begin_descent()
        elif dec is False or self._elapsed() > self.P['operator_timeout']:
            self.target.status = Survivor.STATUS_REJECTED if dec is False else Survivor.STATUS_CONFIRMED
            if dec is None:
                self.get_logger().warn('Operator timeout: skipping delivery to survivor %d' % self.target.id)
            self.target = None
            self._publish_survivors()
            self._resume_or_finish()

    def _begin_descent(self):
        c = self.target
        c.status = Survivor.STATUS_DELIVERING
        # Release beside the survivor (on the side facing the base), never onto them.
        dx, dy = self.home[0] - c.x, self.home[1] - c.y
        d = math.hypot(dx, dy)
        ux, uy = (dx / d, dy / d) if d > 0.1 else (1.0, 0.0)
        c.drop = (c.x + self.P['drop_offset'] * ux, c.y + self.P['drop_offset'] * uy)
        n, e, _ = enu_to_ned((c.drop[0], c.drop[1], 0.0), self.home)
        self.goal = [n, e, self._z(self.P['drop_altitude'])]
        self._set_state('DESCEND', 'descending to %.1f m over survivor %d' % (self.P['drop_altitude'], c.id))
        self._publish_survivors()

    def _st_descend(self):
        if not self._check_offboard():
            return
        self._carrot(1.0, min(self.P['vertical_speed'], 1.2))
        if self._arrived(0.8):
            self.settle_since = None
            self._set_state('HOLD_DROP', 'stabilising for release')

    def _st_hold_drop(self):
        if not self._check_offboard():
            return
        self._carrot(0.5, 0.5)
        p, v = self._pos(), self._vel()
        herr = math.hypot(p[0] - self.goal[0], p[1] - self.goal[1])
        speed = math.sqrt(sum(x * x for x in v))
        steady = herr < self.P['drop_position_tolerance'] and speed < self.P['drop_velocity_tolerance']
        self.detail = 'hold: err %.2f m, speed %.2f m/s' % (herr, speed)
        if steady:
            self.settle_since = self.settle_since or self._now()
        else:
            self.settle_since = None
        timeout = self._elapsed() > self.P['drop_max_wait']
        if (self.settle_since and self._now() - self.settle_since >= self.P['drop_settle_time']) or timeout:
            if timeout:
                self.get_logger().warn('Drop hold timeout (err %.2f m, speed %.2f m/s): releasing anyway'
                                       % (herr, speed))
            if not self.release_cli.service_is_ready():
                self.get_logger().error('payload_controller /uav/payload/release not available')
                self.detail = 'waiting for payload controller'
                return
            self.release_future = self.release_cli.call_async(ReleasePackage.Request(bay=0))
            self.release_pos = p
            self._set_state('RELEASE', 'releasing package over survivor %d' % self.target.id)

    def _st_release(self):
        if not self._check_offboard():
            return
        self._carrot(0.5, 0.5)
        if not self.release_future.done():
            if self._elapsed() > 5.0:
                self.get_logger().error('Release service timeout')
                self.release_future = self.release_cli.call_async(ReleasePackage.Request(bay=0))
                self.state_t = self._now()
            return
        res = self.release_future.result()
        c = self.target
        if res is not None and res.success:
            c.status = Survivor.STATUS_DELIVERED
            c.bay = res.bay
            self.packages_left = res.packages_remaining
            self.delivered += 1
            self.get_logger().info('PACKAGE RELEASED (bay %d) for survivor %d at %.1f m AGL; %d left'
                                   % (res.bay, c.id, self.home[2] - self.release_pos[2], self.packages_left))
        else:
            self.get_logger().error('Release failed: %s' % (res.message if res else 'no response'))
            c.status = Survivor.STATUS_NO_PAYLOAD
            self.packages_left = 0
        self._publish_survivors()
        self._set_state('POST_DROP', 'hovering while the package falls')

    def _st_post_drop(self):
        if not self._check_offboard():
            return
        self._carrot(0.5, 0.5)
        if self._elapsed() > self.P['post_drop_wait']:
            self.goal = [self.goal[0], self.goal[1], self._z(self.P['scan_altitude'])]
            self._set_state('CLIMB', 'climbing back to survey altitude')

    def _st_climb(self):
        if not self._check_offboard():
            return
        self._carrot(0.5, self.P['vertical_speed'])
        if self._arrived():
            self.target = None
            if self.packages_left <= 0:
                for c in self.queue:
                    c.status = Survivor.STATUS_NO_PAYLOAD
                self.queue = []
            self._resume_or_finish()

    def _resume_or_finish(self):
        if self.queue and self.packages_left > 0 and (self.P['deliver_during_survey'] or self.resume_point is None):
            self._start_delivery(self._pop_nearest())
        elif self.resume_point is not None:
            self.goal = list(self.resume_point)
            self._set_state('RESUME', 'returning to the survey line')
        else:
            self._next_after_survey()

    def _st_resume(self):
        if not self._check_offboard():
            return
        self._carrot(self.P['cruise_speed'], self.P['vertical_speed'])
        if self.queue and self.P['deliver_during_survey'] and self.packages_left > 0:
            self._start_delivery(self._pop_nearest())
            return
        if self._arrived(1.5):
            self.resume_point = None
            self._set_state('SURVEY', 'survey resumed')
            self._goal_wp()

    def _go_home(self):
        self.goal = [0.0, 0.0, self._z(self.P['scan_altitude'])]
        self._set_state('RETURN', 'returning to the relief base')

    def _st_return(self):
        if not self._check_offboard():
            return
        self._carrot(self.P['cruise_speed'], self.P['vertical_speed'])
        if self._arrived(1.0):
            self._cmd(VehicleCommand.VEHICLE_CMD_NAV_LAND)
            self._set_state('LAND', 'landing at the helipad')

    def _st_land(self):
        if self.status.arming_state == VehicleStatus.ARMING_STATE_DISARMED:
            self._set_state('DONE', 'landed and disarmed')
            self._write_report()
            if self.P['loop'] and not self.aborted:
                self._set_state('RELOAD', 'mission %d done, reloading packages' % self.run)
        elif self._elapsed() > 2.0 and self.status.nav_state != VehicleStatus.NAVIGATION_STATE_AUTO_LAND \
                and int(self._elapsed() * 20) % 40 == 0:
            self._cmd(VehicleCommand.VEHICLE_CMD_NAV_LAND)

    def _st_done(self):
        pass

    def _st_reload(self):
        if self.reload_future is None:
            if self._elapsed() >= self.P['loop_pause'] and self.reload_cli.service_is_ready():
                self.reload_future = self.reload_cli.call_async(Trigger.Request())
            return
        if not self.reload_future.done():
            return
        res, self.reload_future = self.reload_future.result(), None
        if res is not None and res.success:
            self._reset_mission()
            self._publish_survivors()
            self.get_logger().info('===== MISSION %d =====' % self.run)
            self._set_state('WAIT_FOR_PX4', 'starting mission %d' % self.run)
            return
        self.reload_tries += 1
        if self.reload_tries >= 3:
            self.get_logger().error('Loop stopped, packages could not be reloaded: %s'
                                    % (res.message if res else 'no response'))
            self._set_state('DONE', 'reload failed')
        else:
            self.state_t = self._now()  # wait loop_pause again, then retry

    # ============================================================ outputs
    def _survivor_msg(self, c):
        s = Survivor()
        s.id, s.status = c.id, c.status
        s.position = Point(x=c.x, y=c.y, z=0.0)
        s.latitude, s.longitude = c.lat, c.lon
        s.confidence = float(c.conf)
        s.detection_count = c.n
        s.first_seen = c.first_seen if isinstance(c.first_seen, TimeMsg) else TimeMsg()
        s.last_seen = c.last_seen if isinstance(c.last_seen, TimeMsg) else TimeMsg()
        if c.landed:
            s.package_landed = Point(x=c.landed[0], y=c.landed[1], z=0.0)
        s.delivery_error = float(c.delivery_error)
        return s

    def _publish_survivors(self):
        arr = SurvivorArray()
        arr.header.stamp = self._stamp()
        arr.header.frame_id = 'map'
        arr.survivors = [self._survivor_msg(c) for c in self.clusters if c.status != Survivor.STATUS_CANDIDATE]
        self.pub_surv.publish(arr)

    def _publish_plan(self):
        path = Path()
        path.header.frame_id = 'map'
        path.header.stamp = self._stamp()
        pts = [(0.0, 0.0)] + self.survey + [(0.0, 0.0)]
        qx = quat_from_yaw(math.pi / 2 - self.yaw)
        for n, e in pts:
            ps = PoseStamped()
            ps.header = path.header
            x, y, z = ned_to_enu((n, e, self._z(self.P['scan_altitude'])), self.home)
            ps.pose.position = Point(x=x, y=y, z=z)
            ps.pose.orientation.w, ps.pose.orientation.z = qx[0], qx[3]
            path.poses.append(ps)
        self.pub_plan.publish(path)

    def _publish_status(self):
        m = MissionStatus()
        m.header.stamp = self._stamp()
        m.header.frame_id = 'map'
        m.state, m.detail = self.state, self.detail
        m.waypoint_index, m.waypoint_count = self.wp_idx, len(self.survey)
        m.survey_progress = float(min(1.0, self.flown / max(self.survey_len, 1.0)))
        m.survivors_found = sum(1 for c in self.clusters if c.status not in (Survivor.STATUS_CANDIDATE,
                                                                             Survivor.STATUS_REJECTED))
        m.packages_delivered = self.delivered
        if self.lp is not None:
            x, y, z = ned_to_enu(self._pos(), self.home)
            m.position = Point(x=x, y=y, z=z)
            m.altitude_agl = float(z)
        self.pub_status.publish(m)
        if self.target is not None:
            t = PointStamped()
            t.header = m.header
            t.point = Point(x=self.target.x, y=self.target.y, z=0.0)
            self.pub_target.publish(t)
        self._publish_survivors()

    def _write_report(self):
        if self.report_written or (self.run > 1 and self.mission_start is None):
            return
        self.report_written = True
        os.makedirs(self.report_dir, exist_ok=True)
        tag = datetime.now().strftime('%Y%m%d_%H%M%S')
        rows = []
        for c in self.clusters:
            if c.status == Survivor.STATUS_CANDIDATE:
                continue
            gt, gerr = None, float('nan')
            for s in self.gt:
                d = math.hypot(s['x'] - c.x, s['y'] - c.y)
                if d < 10.0 and (gt is None or d < gerr):
                    gt, gerr = s, d
            rows.append({
                'id': c.id, 'status': STATUS_NAMES.get(c.status, str(c.status)),
                'world_x': round(c.x, 2), 'world_y': round(c.y, 2),
                'latitude': round(c.lat, 7), 'longitude': round(c.lon, 7),
                'detections': c.n, 'confidence': round(c.conf, 3),
                'bay': c.bay, 'package_x': round(c.landed[0], 2) if c.landed else '',
                'package_y': round(c.landed[1], 2) if c.landed else '',
                'delivery_error_m': round(c.delivery_error, 2) if c.delivery_error >= 0 else '',
                'ground_truth_id': gt['id'] if gt else '',
                'geotag_error_m': round(gerr, 2) if gt else '',
            })
        missed = [s['id'] for s in self.gt if not any(r['ground_truth_id'] == s['id'] for r in rows)]
        summary = {
            'mission_number': self.run,
            'finished': datetime.now().isoformat(timespec='seconds'),
            'mission_time_s': round(self._now() - self.mission_start, 1) if self.mission_start else None,
            'final_state': self.state, 'survivors_reported': len(rows), 'packages_delivered': self.delivered,
            'ground_truth_survivors': len(self.gt), 'missed_ground_truth_ids': missed,
            'survivors': rows,
        }
        jpath = os.path.join(self.report_dir, 'mission_%s.json' % tag)
        cpath = os.path.join(self.report_dir, 'survivors_%s.csv' % tag)
        with open(jpath, 'w') as f:
            json.dump(summary, f, indent=2)
        if rows:
            with open(cpath, 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
        self.get_logger().info('=' * 70)
        self.get_logger().info('MISSION REPORT  (%s)' % jpath)
        for r in rows:
            self.get_logger().info('  survivor %(id)d %(status)-10s lat %(latitude).7f lon %(longitude).7f  '
                                   'world (%(world_x)7.2f,%(world_y)7.2f)  geotag err %(geotag_error_m)s m  '
                                   'drop err %(delivery_error_m)s m' % r)
        if self.gt:
            self.get_logger().info('  ground-truth survivors missed: %s' % (missed or 'none'))
        self.get_logger().info('=' * 70)


def main(args=None):
    rclpy.init(args=args)
    node = MissionManager()
    try:
        spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node._write_report()
        except Exception as e:  # noqa: BLE001
            node.get_logger().error('report failed: %s' % e)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
