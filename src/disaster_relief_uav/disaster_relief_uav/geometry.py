"""Frame conventions, geodesy and camera geometry (no ROS dependencies).

Frames
------
* world (ENU)   Gazebo world frame: x = East, y = North, z = Up. RViz "map" frame.
* local (NED)   PX4 local frame: x = North, y = East, z = Down. Origin = EKF origin,
                which is where the vehicle booted (the helipad). ``home_enu`` is the
                world-ENU position of that origin (the IMU / base_link at boot).
* body (FRD)    PX4 body frame: x = Forward, y = Right, z = Down.
* camera        Down-looking camera. Image top = body forward, image right = body right
                (this follows from mounting a Gazebo camera, which looks along its +X,
                with pitch = +90 deg on the FLU base_link).
"""
import math

EARTH_RADIUS = 6371000.0  # same constant as PX4's map projection


# --------------------------------------------------------------- quaternions
def quat_rotate(q, v):
    """Rotate vector v by unit quaternion q = (w, x, y, z)."""
    w, x, y, z = q
    # t = 2 * cross(q.xyz, v)
    tx = 2.0 * (y * v[2] - z * v[1])
    ty = 2.0 * (z * v[0] - x * v[2])
    tz = 2.0 * (x * v[1] - y * v[0])
    return (v[0] + w * tx + (y * tz - z * ty),
            v[1] + w * ty + (z * tx - x * tz),
            v[2] + w * tz + (x * ty - y * tx))


def quat_to_euler(q):
    """(w,x,y,z) -> (roll, pitch, yaw) using the aerospace ZYX convention."""
    w, x, y, z = q
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


def quat_from_yaw(yaw):
    return (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))


def quat_multiply(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw)


# Rotation taking FRD-body->NED attitude to FLU-body->ENU attitude:
#   q_enu_flu = Q_ENU_NED * q_ned_frd * Q_FRD_FLU
_S = math.sqrt(0.5)
Q_ENU_NED = (0.0, _S, _S, 0.0)      # swaps x/y and flips z
Q_FRD_FLU = (0.0, 1.0, 0.0, 0.0)    # 180 deg about x


def q_ned_frd_to_enu_flu(q):
    return quat_multiply(quat_multiply(Q_ENU_NED, q), Q_FRD_FLU)


def tilt_angle(q_ned_frd):
    """Angle between body z and the vertical (rad)."""
    bz = quat_rotate(q_ned_frd, (0.0, 0.0, 1.0))
    return math.acos(max(-1.0, min(1.0, bz[2])))


# -------------------------------------------------------------- frame maps
def ned_to_enu(ned, home_enu=(0.0, 0.0, 0.0)):
    return (home_enu[0] + ned[1], home_enu[1] + ned[0], home_enu[2] - ned[2])


def enu_to_ned(enu, home_enu=(0.0, 0.0, 0.0)):
    return (enu[1] - home_enu[1], enu[0] - home_enu[0], -(enu[2] - home_enu[2]))


# ----------------------------------------------------------------- geodesy
def ned_to_geo(north, east, ref_lat, ref_lon):
    """Azimuthal equidistant reprojection, identical to PX4 MapProjection::reproject."""
    lat0, lon0 = math.radians(ref_lat), math.radians(ref_lon)
    xr, yr = north / EARTH_RADIUS, east / EARTH_RADIUS
    c = math.hypot(xr, yr)
    if c < 1e-12:
        return ref_lat, ref_lon
    sc, cc = math.sin(c), math.cos(c)
    lat = math.asin(cc * math.sin(lat0) + xr * sc * math.cos(lat0) / c)
    lon = lon0 + math.atan2(yr * sc, c * math.cos(lat0) * cc - xr * math.sin(lat0) * sc)
    return math.degrees(lat), math.degrees(lon)


def geo_to_ned(lat, lon, ref_lat, ref_lon):
    """Inverse of ned_to_geo (PX4 MapProjection::project)."""
    lat0, lon0 = math.radians(ref_lat), math.radians(ref_lon)
    la, lo = math.radians(lat), math.radians(lon)
    cos_d = math.sin(lat0) * math.sin(la) + math.cos(lat0) * math.cos(la) * math.cos(lo - lon0)
    cos_d = max(-1.0, min(1.0, cos_d))
    c = math.acos(cos_d)
    k = 1.0 if abs(c) < 1e-12 else c / math.sin(c)
    north = k * (math.cos(lat0) * math.sin(la) - math.sin(lat0) * math.cos(la) * math.cos(lo - lon0)) * EARTH_RADIUS
    east = k * math.cos(la) * math.sin(lo - lon0) * EARTH_RADIUS
    return north, east


# ------------------------------------------------------------------ camera
class DownCamera:
    """Pinhole model of the nadir camera rigidly mounted on the body."""

    def __init__(self, width, height, hfov, lever_arm_frd=(0.0, 0.0, 0.0), fx=None, fy=None, cx=None, cy=None):
        self.width, self.height = width, height
        self.fx = fx if fx else (width / 2.0) / math.tan(hfov / 2.0)
        self.fy = fy if fy else self.fx
        self.cx = cx if cx is not None else width / 2.0
        self.cy = cy if cy is not None else height / 2.0
        self.lever = lever_arm_frd

    @property
    def hfov(self):
        return 2.0 * math.atan(self.width / 2.0 / self.fx)

    @property
    def vfov(self):
        return 2.0 * math.atan(self.height / 2.0 / self.fy)

    def pixel_ray_body(self, u, v):
        """Unit-less ray (FRD body frame) through pixel (u, v)."""
        return (-(v - self.cy) / self.fy, (u - self.cx) / self.fx, 1.0)

    def pixel_to_plane(self, u, v, pos_ned, q_ned_frd, plane_z_ned):
        """Intersect the ray through (u, v) with the horizontal plane z = plane_z_ned.
        Returns the NED point or None if the ray does not hit the plane in front."""
        d = quat_rotate(q_ned_frd, self.pixel_ray_body(u, v))
        lever = quat_rotate(q_ned_frd, self.lever)
        o = (pos_ned[0] + lever[0], pos_ned[1] + lever[1], pos_ned[2] + lever[2])
        if d[2] <= 1e-6:
            return None
        t = (plane_z_ned - o[2]) / d[2]
        if t <= 0:
            return None
        return (o[0] + t * d[0], o[1] + t * d[1], plane_z_ned)

    def footprint(self, pos_ned, q_ned_frd, plane_z_ned):
        corners = [(0, 0), (self.width, 0), (self.width, self.height), (0, self.height)]
        pts = [self.pixel_to_plane(u, v, pos_ned, q_ned_frd, plane_z_ned) for u, v in corners]
        return None if any(p is None for p in pts) else pts

    def ground_size(self, height_agl):
        """(across-track, along-track) footprint size in metres for a level vehicle."""
        return (2 * height_agl * math.tan(self.hfov / 2), 2 * height_agl * math.tan(self.vfov / 2))
