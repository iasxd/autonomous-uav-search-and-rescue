#!/usr/bin/env python3
"""Offline dry run of the mission logic -- no ROS, Gazebo or PX4 required.

Runs the real ``mission_manager.MissionManager`` against:
  * stubbed rclpy / message packages,
  * a kinematic PX4 stand-in (offboard mode, arming, setpoint tracking, AUTO_LAND),
  * synthetic detections: the ground-truth survivors are projected through the
    same camera model the detector uses (pixel noise, missed detections, a
    false positive), then geolocated exactly like human_detector does,
  * a payload stand-in (release service + package landing feedback).

    python3 tools/mission_dryrun.py [--auto-confirm false] [--deliver-after-survey] [--seed 1] [-q]

Useful to tune survey / clustering / delivery parameters quickly.
"""
import argparse
import copy
import math
import os
import random
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, PKG)


# =============================================================================
# Minimal stand-ins for rclpy and the message packages
# =============================================================================
class Msg:
    _defaults = {}

    def __init__(self, **kw):
        for k, v in self._defaults.items():
            object.__setattr__(self, k, copy.deepcopy(v))
        for k, v in kw.items():
            object.__setattr__(self, k, v)

    def __getattr__(self, name):
        if name.startswith('__'):
            raise AttributeError(name)
        v = Msg()
        object.__setattr__(self, name, v)
        return v


def msg_class(name, defaults=None, module='stub.msg', **consts):
    return type(name, (Msg,), dict(_defaults=defaults or {}, __module__=module, **consts))


class TimeMsg(Msg):
    _defaults = {'sec': 0, 'nanosec': 0}


def srv_class(name, req_defaults=None):
    return type(name, (), {'Request': msg_class(name + 'Request', req_defaults or {}),
                           'Response': msg_class(name + 'Response')})


def install_stubs():
    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m
        return m

    class _Enum:
        BEST_EFFORT = RELIABLE = TRANSIENT_LOCAL = VOLATILE = KEEP_LAST = 0
    mod('rclpy', init=lambda *a, **k: None, ok=lambda: True, shutdown=lambda: None, spin=lambda n: None)
    mod('rclpy.qos', QoSProfile=lambda **k: None, ReliabilityPolicy=_Enum, DurabilityPolicy=_Enum,
        HistoryPolicy=_Enum, qos_profile_sensor_data=None)
    mod('rclpy.node', Node=StubNode)
    mod('builtin_interfaces'), mod('builtin_interfaces.msg', Time=TimeMsg)
    S = dict(STATUS_CANDIDATE=0, STATUS_CONFIRMED=1, STATUS_VERIFYING=2, STATUS_DELIVERING=3, STATUS_DELIVERED=4,
             STATUS_REJECTED=5, STATUS_NO_PAYLOAD=6)
    mod('disaster_relief_interfaces')
    mod('disaster_relief_interfaces.msg', Survivor=msg_class('Survivor', **S),
        SurvivorArray=msg_class('SurvivorArray', {'survivors': []}), MissionStatus=msg_class('MissionStatus'),
        PackageLanding=msg_class('PackageLanding'), PayloadStatus=msg_class('PayloadStatus'))
    mod('disaster_relief_interfaces.srv', ReleasePackage=srv_class('ReleasePackage', {'bay': 0}))
    mod('geometry_msgs'), mod('geometry_msgs.msg', Point=msg_class('Point', {'x': 0.0, 'y': 0.0, 'z': 0.0}),
                              PointStamped=msg_class('PointStamped'), PoseStamped=msg_class('PoseStamped'))
    mod('nav_msgs'), mod('nav_msgs.msg', Path=msg_class('Path', {'poses': []}))
    mod('std_srvs'), mod('std_srvs.srv', Trigger=srv_class('Trigger'))
    mod('vision_msgs'), mod('vision_msgs.msg', Detection2DArray=msg_class('Detection2DArray', {'detections': []}))
    pm = 'px4_msgs.msg'
    mod('px4_msgs'), mod('px4_msgs.msg',
                         OffboardControlMode=msg_class('OffboardControlMode', module=pm),
                         TrajectorySetpoint=msg_class('TrajectorySetpoint', module=pm),
                         VehicleCommand=msg_class('VehicleCommand', module=pm, VEHICLE_CMD_DO_SET_MODE=176,
                                                  VEHICLE_CMD_COMPONENT_ARM_DISARM=400, VEHICLE_CMD_NAV_LAND=21),
                         VehicleLocalPosition=msg_class('VehicleLocalPosition', module=pm),
                         VehicleStatus=msg_class('VehicleStatus', module=pm, NAVIGATION_STATE_OFFBOARD=14,
                                                 NAVIGATION_STATE_AUTO_LAND=18, NAVIGATION_STATE_AUTO_LOITER=4,
                                                 ARMING_STATE_DISARMED=1, ARMING_STATE_ARMED=2))


class Clock:
    t = 0.0

    def now(self):
        t = Clock.t
        return types.SimpleNamespace(nanoseconds=int(t * 1e9),
                                     to_msg=lambda: TimeMsg(sec=int(t), nanosec=int((t % 1) * 1e9)))


class Logger:
    quiet = False

    def _p(self, lvl, s):
        if not Logger.quiet or lvl != 'INFO' or any(k in s for k in ('CONFIRMED', 'RELEASED', 'landed at',
                                                                      'verified', 'REPORT', 'survivor ', 'rejected',
                                                                      '====', 'missed', 'Survey')):
            print('[%7.1fs] %-5s %s' % (Clock.t, lvl, s))

    def info(self, s):
        self._p('INFO', s)

    def warn(self, s):
        self._p('WARN', s)

    warning = warn

    def error(self, s):
        self._p('ERROR', s)


class Future:
    def __init__(self, res=None):
        self._res = res

    def done(self):
        return self._res is not None

    def result(self):
        return self._res


class StubNode:
    overrides = {}
    bus = None

    def __init__(self, name):
        self._params = {}
        self.timers = []
        self._clock = Clock()

    def declare_parameter(self, name, default):
        self._params[name] = StubNode.overrides.get(name, default)

    def get_parameter(self, name):
        return types.SimpleNamespace(value=self._params[name])

    def get_clock(self):
        return self._clock

    def get_logger(self):
        return Logger()

    def create_publisher(self, typ, topic, qos):
        return types.SimpleNamespace(publish=lambda m, t=topic: StubNode.bus.on_publish(t, m))

    def create_subscription(self, typ, topic, cb, qos, **kw):
        StubNode.bus.subs.setdefault(topic, []).append(cb)

    def create_timer(self, period, cb, **kw):
        t = [period, 0.0, cb]
        self.timers.append(t)
        return t

    def destroy_timer(self, t):
        if t in self.timers:
            self.timers.remove(t)

    def get_topic_names_and_types(self):
        # what a PX4 v1.18 uXRCE-DDS agent advertises (versioned topic names)
        return [('/fmu/out/vehicle_status_v4', ['px4_msgs/msg/VehicleStatus']),
                ('/fmu/out/vehicle_local_position_v1', ['px4_msgs/msg/VehicleLocalPosition']),
                ('/fmu/out/vehicle_odometry', ['px4_msgs/msg/VehicleOdometry'])]

    def create_client(self, typ, name):
        return StubNode.bus.client(name)

    def create_service(self, typ, name, cb):
        StubNode.bus.services[name] = (typ, cb)

    def destroy_node(self):
        pass


# =============================================================================
# World stand-ins
# =============================================================================
class Bus:
    """Routes topics, emulates PX4 and the payload controller, synthesises detections."""

    def __init__(self, args, gt, cam, home):
        self.subs, self.services = {}, {}
        self.rng = random.Random(args.seed)
        self.gt, self.cam, self.home = gt, cam, home
        self.pos = [0.0, 0.0, 0.0]
        self.vel = [0.0, 0.0, 0.0]
        self.yaw = math.pi / 2  # spawned facing east
        self.armed = False
        self.nav = 4
        self.sp = None
        self.sp_t = -1.0
        self.packages = 3
        self.pending_landings = []
        self.max_tilt_proxy = 0.0
        self.false_positive = (60.0, 22.0)   # a rubble pile that fools YOLO a few times
        self.fp_budget = 4
        self.landings = []

    def client(self, name):
        bus = self

        class C:
            def service_is_ready(self):
                return True

            def call_async(self, req):
                return bus.release(req)
        return C()

    # ------------------------------------------------------------- PX4 side
    def on_publish(self, topic, m):
        if topic.endswith('trajectory_setpoint'):
            self.sp = (list(m.position), list(m.velocity), m.yaw)
            self.sp_t = Clock.t
        elif topic.endswith('vehicle_command'):
            if m.command == 176 and m.param2 == 6.0 and Clock.t - self.sp_t < 0.5:
                self.nav = 14
            elif m.command == 400:
                self.armed = m.param1 == 1.0
            elif m.command == 21:
                self.nav = 18

    def step(self, dt):
        if self.armed and self.nav == 14 and self.sp is not None:
            if Clock.t - self.sp_t > 0.5:      # offboard loss failsafe
                self.nav = 4
            p, v, yaw = self.sp
            for i in range(3):                  # well-tuned position loop: 2nd-order tracking
                acc = 4.0 * (p[i] - self.pos[i]) + 3.0 * (v[i] - self.vel[i])
                self.vel[i] += acc * dt
                self.pos[i] += self.vel[i] * dt
            self.yaw += max(-0.5 * dt, min(0.5 * dt, (yaw - self.yaw + math.pi) % (2 * math.pi) - math.pi))
        elif self.nav == 18 and self.armed:
            self.vel = [0.0, 0.0, 0.7]
            self.pos[2] = min(0.0, self.pos[2] + 0.7 * dt)
            if self.pos[2] >= 0.0:
                self.armed, self.nav = False, 4
        lp = sys.modules['px4_msgs.msg'].VehicleLocalPosition(
            x=self.pos[0], y=self.pos[1], z=self.pos[2], vx=self.vel[0], vy=self.vel[1], vz=self.vel[2],
            xy_valid=True, z_valid=True, xy_global=True, ref_lat=26.1542, ref_lon=85.8918)
        st = sys.modules['px4_msgs.msg'].VehicleStatus(nav_state=self.nav, arming_state=2 if self.armed else 1,
                                                       pre_flight_checks_pass=True)
        self.deliver('/fmu/out/vehicle_local_position_v1', lp)
        self.deliver('/fmu/out/vehicle_status_v4', st)
        for item in list(self.pending_landings):
            if Clock.t >= item[0]:
                self.pending_landings.remove(item)
                self.deliver('/uav/payload/landed', item[1])

    def deliver(self, topic, m):
        for cb in self.subs.get(topic, []):
            cb(m)

    # ---------------------------------------------------------- payload side
    def release(self, req):
        R = sys.modules['disaster_relief_interfaces.srv'].ReleasePackage.Response
        if self.packages <= 0:
            return Future(R(success=False, bay=0, packages_remaining=0, message='empty'))
        bay = 4 - self.packages
        self.packages -= 1
        # package falls from the bay; small offset from horizontal velocity + bounce
        x, y, z = (self.home[0] + self.pos[1], self.home[1] + self.pos[0], self.home[2] - self.pos[2])
        fall = math.sqrt(2 * max(z, 0.1) / 9.81)
        lx = x + self.vel[1] * fall + self.rng.gauss(0, 0.1)
        ly = y + self.vel[0] * fall + self.rng.gauss(0, 0.1)
        P = sys.modules['geometry_msgs.msg'].Point
        L = sys.modules['disaster_relief_interfaces.msg'].PackageLanding(
            bay=bay, release_position=P(x=x, y=y, z=z), landed_position=P(x=lx, y=ly, z=0.035),
            fall_time=fall, impact_speed=9.81 * fall)
        self.pending_landings.append((Clock.t + fall + 1.0, L))
        self.landings.append((bay, lx, ly))
        return Future(R(success=True, bay=bay, packages_remaining=self.packages, message='ok'))

    # ------------------------------------------------------ detector side
    def detections(self, target_h=0.8):
        from disaster_relief_uav.geometry import quat_from_yaw
        q = quat_from_yaw(self.yaw)
        dets = []
        cam = self.cam
        targets = [(s['x'], s['y'], s['id']) for s in self.gt]
        if self.fp_budget > 0:
            targets.append(self.false_positive + (-1,))
        for (x, y, sid) in targets:
            # world -> NED relative to camera, then body (level flight, yaw only)
            n, e = y - self.home[1], x - self.home[0]
            d = (self.home[2] - target_h) - self.pos[2]
            cy, sy = math.cos(self.yaw), math.sin(self.yaw)
            dn, de = n - self.pos[0], e - self.pos[1]
            bx, by = cy * dn + sy * de - cam.lever[0], -sy * dn + cy * de
            if d <= 0.5:
                continue
            u = cam.cx + cam.fx * by / d + self.rng.gauss(0, 3)
            v = cam.cy - cam.fy * bx / d + self.rng.gauss(0, 3)
            if not (10 < u < cam.width - 10 and 10 < v < cam.height - 10):
                continue
            alt = self.home[2] - self.pos[2]
            p_det = 0.85 if alt < 20 else 0.4
            if sid == -1:
                p_det = 0.5
            if self.rng.random() > p_det:
                continue
            if sid == -1:
                self.fp_budget -= 1
            hit = cam.pixel_to_plane(u, v, self.pos, q, self.home[2] - target_h)
            if hit is None:
                continue
            wx, wy = self.home[0] + hit[1], self.home[1] + hit[0]
            dets.append((wx, wy, self.rng.uniform(0.35, 0.8)))
        return dets


def make_det_msg(dets):
    V = sys.modules['vision_msgs.msg']
    arr = V.Detection2DArray()
    arr.header.stamp = Clock().now().to_msg()
    for (x, y, s) in dets:
        d = Msg(results=[Msg()])
        h = d.results[0]
        h.hypothesis.score = s
        h.pose.pose.position.x, h.pose.pose.position.y = x, y
        arr.detections.append(d)
    return arr


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--auto-confirm', default='true')
    ap.add_argument('--deliver-after-survey', action='store_true')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--max-time', type=float, default=1800.0)
    ap.add_argument('-q', '--quiet', action='store_true')
    args = ap.parse_args()
    Logger.quiet = args.quiet

    install_stubs()
    from disaster_relief_uav.geometry import DownCamera
    from disaster_relief_uav import mission_manager as mm

    gt_file = os.path.join(PKG, 'config', 'survivors_ground_truth.yaml')
    report_dir = '/tmp/disaster_relief_dryrun'
    StubNode.overrides = {'auto_confirm': args.auto_confirm.lower() == 'true',
                          'deliver_during_survey': not args.deliver_after_survey,
                          'ground_truth_file': gt_file, 'report_dir': report_dir}
    home = (0.0, 0.0, 0.28)
    cam = DownCamera(960, 720, 1.3, (0.25, 0.0, 0.03))
    bus = Bus(args, [], cam, home)
    StubNode.bus = bus
    node = mm.MissionManager()
    bus.gt = node.gt
    print('ground truth survivors: %s' % [(s['id'], s['x'], s['y']) for s in bus.gt])

    dt, det_period, next_det = 0.01, 0.25, 0.0
    operator_answered = set()
    while Clock.t < args.max_time and node.state != 'DONE':
        Clock.t += dt
        bus.step(dt)
        for tm in node.timers:
            tm[1] += dt
            if tm[1] >= tm[0] - 1e-9:
                tm[1] = 0.0
                tm[2]()
        if Clock.t >= next_det:
            next_det += det_period
            dets = bus.detections()
            for cb in bus.subs.get('/uav/detections', []):
                cb(make_det_msg(dets))
        if node.state == 'AWAIT_OPERATOR' and node.target and node.target.id not in operator_answered \
                and node._elapsed() > 5.0:
            operator_answered.add(node.target.id)
            _typ, cb = bus.services['/uav/mission/confirm_delivery']
            r = cb(None, types.SimpleNamespace(success=False, message=''))
            print('[%7.1fs] OPER  %s' % (Clock.t, r.message))
    node._write_report()
    ok = node.state == 'DONE' and not bus.armed
    print('\nDry run finished: state=%s, sim time %.0f s, packages dropped %d, vehicle %s'
          % (node.state, Clock.t, len(bus.landings), 'landed+disarmed' if not bus.armed else 'STILL ARMED'))
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
