"""Shared ROS helpers: QoS profiles, PX4 odometry buffer, time conversions."""
import bisect
import math
import re
from collections import deque

import rclpy
from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy,
                       qos_profile_sensor_data)

# PX4's uXRCE-DDS bridge publishes BEST_EFFORT / TRANSIENT_LOCAL.
PX4_QOS_SUB = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         history=HistoryPolicy.KEEP_LAST, depth=5)
PX4_QOS_PUB = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         history=HistoryPolicy.KEEP_LAST, depth=1)
LATCHED = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     history=HistoryPolicy.KEEP_LAST, depth=1)
SENSOR_QOS = qos_profile_sensor_data
RELIABLE = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=10)


def spin(node):
    """rclpy.spin with the events-based executor.

    The default executors rebuild their wait set for every message. With /clock arriving at 250 Hz that
    costs up to 80 % of a CPU core (MultiThreadedExecutor) without doing any work.
    """
    try:
        from rclpy.experimental.events_executor import EventsExecutor
    except ImportError:
        rclpy.spin(node)
        return
    ex = EventsExecutor()
    ex.add_node(node)
    ex.spin()


def stamp_to_sec(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def finite(*vals):
    return all(v is not None and math.isfinite(v) for v in vals)


class OdometryBuffer:
    """Short history of PX4 VehicleOdometry samples, looked up by time.

    PX4 timestamps are NOT in the time base of the camera images: the uXRCE-DDS
    client time-syncs them to the agent's wall clock, while Gazebo stamps images
    with simulation time. When ``add`` is given the receive time on the node's
    (sim) clock, the buffer tracks ``offset = receive - px4_stamp`` (the minimum
    over recent samples, i.e. the lowest-latency one) and ``lookup`` converts
    query times from the node clock into PX4 time with it."""

    def __init__(self, horizon_s=2.0, offset_window=200):
        self.horizon_us = int(horizon_s * 1e6)
        self.t = deque()
        self.data = deque()
        self.offsets = deque(maxlen=offset_window)
        self.offset_us = 0

    def add(self, msg, recv_us=None):
        if not finite(msg.position[0], msg.q[0]):
            return
        ts = int(msg.timestamp_sample or msg.timestamp)
        if recv_us is not None:
            off = int(recv_us) - ts
            if self.offsets and abs(off - self.offset_us) > 10 * self.horizon_us:
                self.offsets.clear()  # time base changed (PX4 / sim restart)
            self.offsets.append(off)
            self.offset_us = min(self.offsets)
        if self.t and ts <= self.t[-1]:
            if ts < self.t[-1] - self.horizon_us:  # PX4 restarted / time jumped back
                self.t.clear()
                self.data.clear()
            else:
                return
        self.t.append(ts)
        self.data.append(((float(msg.position[0]), float(msg.position[1]), float(msg.position[2])),
                          (float(msg.q[0]), float(msg.q[1]), float(msg.q[2]), float(msg.q[3])),
                          (float(msg.velocity[0]), float(msg.velocity[1]), float(msg.velocity[2]))))
        while self.t and self.t[0] < ts - self.horizon_us:
            self.t.popleft()
            self.data.popleft()

    def latest(self):
        return (self.t[-1], self.data[-1]) if self.t else (None, None)

    def lookup(self, t_us, max_gap_us=150000):
        """Nearest sample to t_us (node-clock time, converted with the tracked
        offset); falls back to the latest sample if none is close."""
        if not self.t:
            return None
        t_us = t_us - self.offset_us
        ts = list(self.t)
        i = bisect.bisect_left(ts, t_us)
        best = min((j for j in (i - 1, i) if 0 <= j < len(ts)), key=lambda j: abs(ts[j] - t_us))
        if abs(ts[best] - t_us) <= max_gap_us:
            return self.data[best]
        return self.data[-1]


class Px4Subscriber:
    """Subscribe to a PX4 uXRCE-DDS output topic whose exact name depends on the
    PX4 release: since PX4 v1.16 versioned messages get a ``_v<N>`` suffix
    (e.g. v1.18: /fmu/out/vehicle_status_v4, /fmu/out/vehicle_local_position_v1).

    The ROS graph is polled until a topic matching ``<ns>/out/<name>[_vN]`` with
    the expected type appears; an explicit full topic name can be given instead."""

    def __init__(self, node, msg_type, name, callback, qos, ns='/fmu', explicit='', **kw):
        self.node, self.type, self.cb, self.qos, self.kw = node, msg_type, callback, qos, kw
        self.sub = None
        self.topic = None
        self.pattern = re.compile(r'^%s/out/%s(_v\d+)?$' % (re.escape(ns.rstrip('/')), re.escape(name)))
        self.type_name = '%s/msg/%s' % (msg_type.__module__.split('.')[0], msg_type.__name__)
        if explicit:
            self._subscribe(explicit)
        else:
            self.timer = node.create_timer(1.0, self._poll)
            self._poll()

    def _poll(self):
        if self.sub is not None:
            return
        matches = sorted(t for t, types in self.node.get_topic_names_and_types()
                         if self.pattern.match(t) and self.type_name in types)
        if matches:
            self._subscribe(matches[-1])  # highest version if several are present
            self.node.destroy_timer(self.timer)

    def _subscribe(self, topic):
        self.topic = topic
        self.sub = self.node.create_subscription(self.type, topic, self.cb, self.qos, **self.kw)
        self.node.get_logger().info('PX4 topic resolved: %s' % topic)
