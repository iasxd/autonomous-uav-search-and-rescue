"""Unit tests for the ROS-independent geometry / planning code.
Run with:  python3 -m pytest test/test_geometry.py   (or colcon test)."""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from disaster_relief_uav.coverage import lawnmower  # noqa: E402
from disaster_relief_uav.geometry import (DownCamera, geo_to_ned, ned_to_enu, ned_to_geo,  # noqa: E402
                                          q_ned_frd_to_enu_flu, quat_from_yaw, quat_to_euler)

CAM = DownCamera(960, 720, 1.3, lever_arm_frd=(0.25, 0.0, 0.0))


def close(a, b, tol=1e-6):
    return all(abs(x - y) < tol for x, y in zip(a, b))


def test_center_pixel_hits_ground_below_camera():
    p = CAM.pixel_to_plane(480, 360, (10.0, 5.0, -15.0), quat_from_yaw(0.0), 0.0)
    assert close(p, (10.25, 5.0, 0.0))


def test_image_axes_level_north():
    q = quat_from_yaw(0.0)
    top = CAM.pixel_to_plane(480, 0, (0, 0, -10), q, 0.0)
    right = CAM.pixel_to_plane(960, 360, (0, 0, -10), q, 0.0)
    assert top[0] > 4.0 and abs(top[1]) < 1e-6         # image top -> north
    assert right[1] > 6.0 and abs(right[0] - 0.25) < 1e-6  # image right -> east


def test_image_axes_yaw_east():
    q = quat_from_yaw(math.pi / 2)
    top = CAM.pixel_to_plane(480, 0, (0, 0, -10), q, 0.0)
    assert top[1] > 4.0 and abs(top[0]) < 1e-6          # nose east -> image top is east


def test_footprint_size():
    across, along = CAM.ground_size(15.0)
    assert abs(across - 2 * 15 * math.tan(0.65)) < 1e-9
    assert along < across


def test_geo_roundtrip():
    lat, lon = ned_to_geo(120.0, -75.0, 28.2096, 83.9856)
    n, e = geo_to_ned(lat, lon, 28.2096, 83.9856)
    assert abs(n - 120.0) < 1e-3 and abs(e + 75.0) < 1e-3


def test_ned_enu():
    assert close(ned_to_enu((1.0, 2.0, -3.0), (10.0, 20.0, 0.5)), (12.0, 21.0, 3.5))


def test_attitude_conversion():
    # PX4 yaw 0 (nose north) == ROS ENU yaw +90 deg
    _, _, yaw = quat_to_euler(q_ned_frd_to_enu_flu(quat_from_yaw(0.0)))
    assert abs(yaw - math.pi / 2) < 1e-9
    _, _, yaw = quat_to_euler(q_ned_frd_to_enu_flu(quat_from_yaw(math.pi / 2)))
    assert abs(yaw) < 1e-9


def test_lawnmower_covers_area():
    wps, spacing = lawnmower(25, 145, -60, 60, swath=22.0, overlap=0.3)
    assert spacing <= 22.0 * 0.7 + 1e-9
    xs = sorted({x for x, _ in wps})
    assert xs[0] - spacing / 2 <= 25 + 1e-9 and xs[-1] + spacing / 2 >= 145 - 1e-9
    assert len(wps) == 2 * len(xs)


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
