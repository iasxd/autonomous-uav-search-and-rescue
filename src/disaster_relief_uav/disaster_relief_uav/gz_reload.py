"""Put dropped packages back into the payload bays of the landed UAV (Gazebo side).

Talks to gz-transport directly instead of through ros_gz_bridge: the package is in free fall between
the teleport and the re-attachment, so the two have to follow each other within milliseconds.
"""
import threading
import time


def rotate(q, v):
    """Rotate vector v by the unit quaternion q = (w, x, y, z)."""
    w, x, y, z = q
    tx = 2 * (y * v[2] - z * v[1])
    ty = 2 * (z * v[0] - x * v[2])
    tz = 2 * (x * v[1] - y * v[0])
    return (v[0] + w * tx + y * tz - z * ty,
            v[1] + w * ty + z * tx - x * tz,
            v[2] + w * tz + x * ty - y * tx)


class GzReloader:
    def __init__(self, world, uav_model):
        from gz.msgs10.boolean_pb2 import Boolean
        from gz.msgs10.empty_pb2 import Empty
        from gz.msgs10.pose_pb2 import Pose
        from gz.msgs10.pose_v_pb2 import Pose_V
        from gz.msgs10.stringmsg_pb2 import StringMsg
        from gz.transport13 import Node
        self.Boolean, self.Empty, self.Pose, self.Pose_V, self.StringMsg = Boolean, Empty, Pose, Pose_V, StringMsg
        self.node = Node()
        self.world, self.uav = world, uav_model
        self.attach_pubs = {}
        self.attached = {}

    def _uav_pose(self, timeout=3.0):
        """True UAV pose in Gazebo: the PX4 estimate can be decimetres off, more than a bay width."""
        topic = '/world/%s/dynamic_pose/info' % self.world
        got, box = threading.Event(), []

        def cb(msg):
            for p in msg.pose:
                if p.name == self.uav and not got.is_set():
                    box.append(((p.position.x, p.position.y, p.position.z),
                                (p.orientation.w, p.orientation.x, p.orientation.y, p.orientation.z)))
                    got.set()
        self.node.subscribe(self.Pose_V, topic, cb)
        try:
            if not got.wait(timeout):
                raise RuntimeError('no pose of %s on %s' % (self.uav, topic))
        finally:
            self.node.unsubscribe(topic)
        return box[0]

    def _connect(self, bay):
        if bay in self.attach_pubs:
            return
        self.attached[bay] = threading.Event()

        def on_state(msg, ev=self.attached[bay]):
            if msg.data == 'attached':
                ev.set()
        self.node.subscribe(self.StringMsg, '/uav/payload/bay_%d/state' % bay, on_state)
        self.attach_pubs[bay] = self.node.advertise('/uav/payload/bay_%d/attach' % bay, self.Empty)
        time.sleep(0.5)  # discovery

    def reload(self, model, bay, offset):
        """Teleport `model` to `offset` (UAV model frame) and re-create its DetachableJoint."""
        self._connect(bay)
        self.attached[bay].clear()
        for _ in range(3):
            pos, q = self._uav_pose()
            d = rotate(q, offset)
            req = self.Pose()
            req.name = model
            req.position.x, req.position.y, req.position.z = (pos[i] + d[i] for i in range(3))
            req.orientation.w, req.orientation.x, req.orientation.y, req.orientation.z = q
            ok, rep = self.node.request('/world/%s/set_pose' % self.world, req, self.Pose, self.Boolean, 2000)
            if not (ok and rep.data):
                continue
            time.sleep(0.02)  # a few physics steps, so the joint is created at the new pose
            self.attach_pubs[bay].publish(self.Empty())
            if self.attached[bay].wait(1.0):
                return
        raise RuntimeError('Gazebo did not re-attach %s to bay %d' % (model, bay))
